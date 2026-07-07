# SubAgent

单个Agent用久了会有上下文污染问题：一个长对话里塞了重构的中间过程、又混入了写测试这种新任务，无关信息会互相干扰，导致 token 浪费、回复质量下降，解法很直白，**新任务开一个干净上下文的新 Agent 去做**，做完把结果带回来，于是就把SubAgent作为一个Tool让入工具库中，subAgent也是**主从分发**模式（主 Agent 唯一调度，子 Agent 干完汇报），跟 CrewAI/AutoGen 那种多 Agent 互相商量的群聊范式不同——coding 场景下主从更稳，不容易死锁

---

创建SubAgent的方式有两种，Definition：全新定义一个Agent，他有自己的提示词、工具集；Fork：在当前会话的一个分支，他们的使用场景不一样：

1. 定义式可以理解为一个专家，Plan专家，code review专家等等，当任务是固定角色固定职责时，比如代码审查，指定计划就可以使用定义式，因为他们有自己的提示词、工具集还有自己独立的上下文，用来做一个指定方向的任务更好
2. 当任务是临时性的且和主Agent高度相关的，就可以使用Fork，Fork什么都可以做，而且知道的信息也更多

> 通常可以使用多个定义式的agent去探索环境，制定出一个详细的方案，再发布给多个Fork去完成



二者的区别不仅仅是创建的方式，在行为上也有区别：

- 定义式可以是同步执行也可以是异步执行，但Fork必须是异步执行，这是因为Fork继承自父Agent上下文较长，得到相应的时间相对较长，其次Fork的核心场景是主Agent把多个子任务发布出去，这时就可以多个子Agent并行完成

---

对于SubAgent，有很多哪些资源是共享哪些资源是隔离，需要详细设计，且fork和Definition二者会有不同的处理结果，在此之前需要把一个东西先说明白，原则是全部隔离是最安全的，因为**该共享的东西如果被隔离了只是浪费资源不会出错，而该隔离的东西如果被共享了会导致错误行为甚至安全问题**，对于Fork最保险的方式就是全部深拷贝父Agent，对于Definition全部新建，但是不够优雅，我们的代码要尽量的实现资源的合理运用，简单总结下来就是**无状态的可以共享，有状态的不可以共享或者条件共享**

下面我就大致列一些哪些是应该共享的，哪些是隔离的，BigCode当前是寻求方便，大部分都是共享，但并不是就合理，下面是一些例子

- 条件共享：llm客户端，subagent使用同一种模型就共享；工作目录默认继承父agent的work_dir，但设置了worktree就就可以单独创建；上下文对话，fork直接深拷贝

- 共享：trace_id在整棵执行树中共享同一个根 ID，由 TraceManager用于追踪完整调用链；hook_engine共享同一个HookEngine实例，使父 Agent 配置的 hooks 对子 Agent 同样生效

- 隔离：工具注册表由父 Agent 的注册表经过全局禁用、Agent 类型限制、后台白名单和定义黑白名单过滤后注入subagent；max_iterations根据subagent类型自定义

---

定义一个Definition-based使用的是md文件，跟Skill定义结构相同，但语义不同：Skill 的 body 是"按这套 SOP 走"的指令，注入到对话历史里；Agent 的 body 是子 Agent 的**系统提示**，决定它是谁、能干什么，伴随它整个生命周期

下面是代码中保存Agent的数据结构，并不是Agent.md文件

```
AgentDefinition:
    agentType: string           // frontmatter 的 name
    whenToUse: string           // frontmatter 的 description
    tools: string[]             // 工具白名单
    disallowedTools: string[]   // 工具黑名单
    model: string               // inherit / sonnet / opus / haiku
    maxTurns: int               // 最大循环次数
    permissionMode: string      // default / acceptEdits / dontAsk ...
    systemPrompt: string        // Markdown body
    filePath: string            // 定义文件路径
    source: string              // project / user / builtin / plugin
```

---

**子Agent的执行一定要是非交互式**，因为用户面对的只能是父Agent，是无法对agent工具请求进行审批，所以必须是非交互式的权限模式，比如dont_ask或者auto，且工具集里面会和交互有关的工具全部都不可以用，比如AskUserQuestion这类交互性工具

异步Agent的管理需要用到统一的TaskManager管理，这个TaskManager就负责全部后台任务的生命周期，所有的后台任务也会被包装为BackgroundTask，这个BackgroundTask再交给TaskManager管理，由下方的伪代码不难看出，主Agent开AgentLoop一开始就会不断的监听channel，收到通知后向对话中注入一条 <task-notification> 消息，不打断当前对话

```
BackgroundTask:
    id: string
    subAgent: Agent
    task: string
    status: "running" | "completed" | "failed"
    result: string
    startTime: timestamp
    endTime: timestamp
    cancel: CancelFunction
    progress: ProgressTracker   // 工具调用次数、token 消耗、最近活动
    
# TaskManager
function launch(context, agent, task) -> taskID:
    taskID = generateID()
    bg = new BackgroundTask(id: taskID, status: "running")
    tasks[taskID] = bg
    runAsync:
        try:
            bg.result = agent.runToCompletion(context, task)
            bg.status = "completed"
        catch panic as p:
            bg.status = "failed"
        finally:
            notifyChannel.send(taskID)
    return taskID
```

该系统有三种方式进入异步Agent，有三种触发方式，调用时指定、超时自动以及手动切换，最简单就是调用时指定，直接交给TaskManager管理就行，而超时自动和手动切换，是需要把同步转化为异步，实现的方式也比较简单，下面是转换要明白的点

1. **subAgent的运行本来就是跟页面是解耦的**，二者没有什么特殊的联系，subAgent也是以流的方式运行，不停的向外面抛事件，UI拿到这些事件就进行渲染，这里的前台转后台，也可以理解为UI收到了一个转化事件，不再等待subAgent完成
2. 转化的过程实际上就是把subAgent通过adoptRunning包装成BackgroundTask，而这个subAgent流是一个独立的个体，我们并不需要去动真正的subAgent实例，把这个流用BackgroundTask包装起来即可
3. 这个流在包装的过程中，会实现一个监听的转化，从前台监听到后台监听，中间的空隙若不做处理会出现事件的遗漏，所以不能直接监听这个subAgent流，这个subAgent流事件需要进入到一个channel，而前台后台再去监听channel，这样就不会发生事件的遗漏

**前台和后台只是不同的消费者**，前台需要监听发出的事件进行渲染，而后台需要监听结束的事件进行结果的返回（其实我为了方便，前台也只是监听结束的事件，在SubAgent运行中的UI一直都是Calling SubAgent...）

---

对于子Agent的工具集，只能是父Agent的子集，所以子Agent的工具集是通过父Agent过滤得到的，会经过以下的几个过滤，前三层都是系统定死的过滤网，对父Agent工具集过滤后才进行Agent自己的能力边界过滤

1. 全局禁止列表 ALL_AGENT_DISALLOWED_TOOLS：比如Agent、AskUserQuestion等交互性Tool，这些工具是subAgent绝对禁止使用的，和功能任务无关
2. 自定义 Agent 额外禁止 CUSTOM_AGENT_DISALLOWED_TOOLS：用户或项目定义的 Agent 有额外限制
3. 后台 Agent 白名单 ASYNC_AGENT_ALLOWED_TOOLS：白名单逻辑，只要在后台运行只能是这些工具
4. Agent 定义中的tools与disallowedTools：最后一层才是Agent自己的业务能力边界





# WorkTree

在有异步subagent工作时，这时主agent和subagent用的是同一套文件系统，这时可能会出现两个agent都是修改一份文件，由于效率问题我们不可能每次读写os里面的文件都加上个读写锁，这时就需要用worktree来解决这个隔离问题

worktree之前还有一个分支，但是分支是无法解决这个问题的，因为branch只能绝对当前磁盘上是哪一个版本的项目，一个磁盘空间在同一个时刻只能处在一个分支，一个项目不可能同时处于两个分支，但是worktree不一样，他是直接把当前项目复制成另一个副本，这个副本有此前项目的全部信息（可以理解为fork），这样不同agent就可以在不同的文件下进行工作，且这种模式下文件隔离，仓库共享，恰恰是我们需要的



## 数据结构

一个agent可以有多个worktree，所以需要有一个WorkTreeManager，可以把WorktreeManager理解为Worktree的总控制器，负责Worktree的完整生命周期，它不仅管理 Worktree 目录，还管理当前 Agent 的执行上下文，设计字段如下

```
WorktreeManager:
    repoRoot: string	 	# 主Git仓库的根目录
    worktreeDir: string		# Worktree统一存放目录，表示创建的Worktree都存放在哪里
    lock: Mutex				# 互斥锁，用于防止多个异步操作同时修改Worktree状态
    active: Map<string, Worktree>	# 当前已知的Worktree集合
    fileCache: FileCache			# 
    currentSession: WorktreeSession | null
```

下面是Worktree字段的设计

```
Worktree:
    name: string		# Worktree的逻辑名称
    path: string		# Worktree的实际文件系统路径
    branch: string		# Worktree当前绑定的分支
    basedOn: string		# Worktree基于哪个起点创建
    headCommit: string	# Worktree记录时的 HEAD
    created: timestamp	# 创建时间
```



## 创建

在创建WorkTree时，必须验证名字的安全性，因为Worktree的名称会被用作文件系统的目录名和Git的分支名，LLM 生成的输入不可信，如果不做验证，可能传入类似 ../../etc/passwd 的名称。一旦你把它拼到路径里，Worktree 就可能被创建到系统目录下，这是经典的路径遍历攻击

验证规则：只允许大小写字母、数字、点号、连字符和下划线，总长度不超过 64，名称可以包含 / 作为嵌套分隔符（比如 Agent Team 的 team-refactor/alice ），按 / 分割后每一段独立校验， . 和 .. 这类特殊路径段也要显式拒绝

```
输入名称
  ↓
验证名称是否合法
  ↓
确认 Manager 中没有同名 Worktree
  ↓
生成目录名和 Git 分支名
  ↓
检查磁盘上是否已经存在可恢复的 Worktree
  ↓
存在：直接恢复
不存在：执行 git worktree add
```

首先创建一个WorkTree，有两个关键参数，name以及commit，由name可以得到当前WorkTree应该存放的dir_name还有branch_name，而commit就可以得到当前WorkTree的起始commit

创建时存在一个恢复功能，当已经有对应的WorkTree时不再创造直接复用即可，复用的主要判断如下

```
1. 预期路径是否存在
2. 该路径是否是有效的 Git Worktree
3. 是否属于当前主仓库
4. 是否是 MewCode 预期管理的那个 Worktree   # 这个WorkTree对应的branch_name以及dir_name是否一致
5. 当前是否没有被其他 Agent 占用
```

> 可以看到是否复用居然不对baseCommit还有currentHead进行判断，这个显然是不合理的，这样的得到的worktree明明和我们指定的commit时不一定一样，而且是很大概率的不一样
>
> 所以快速恢复隐含前提是：同一个 name 代表同一个长期任务，调用方想继续旧现场，而不是重新获得指定 Commit 的原始文件
>
> 就我感觉这个复用的逻辑并不好，我后续可能会进行完善修改，宁愿多耗费一些资源还有时间也不想有错误的风险



## 创建后配置

git worktree add 创建了一个干净的工作目录，但这个目录缺少主仓库里已有的一些运行时依赖。直接让 Agent 进去工作，很多东西会报错或行为不一致，他还缺少的东西如下

- 本地配置文件：settings.local.json 存放密钥和环境变量等不入库的配置，Worktree 是一个全新的目录，不会自动拥有这些文件，需要从主仓库复制过去
- Git Hooks 配置：Worktree 共享主仓库的 .git 目录，但 core.hooksPath 配置不会自动继承到 Worktree 的工作区
- 软链接大目录：node_modules 、 .venv 、 vendor 这些依赖目录可能占几百 MB，每个 Worktree 都复制一份会迅速耗尽磁盘，软链接到主仓库的对应目录，所有 Worktree 共享同一份依赖
- 复制被忽略但需要的文件，有些文件被 .gitignore 忽略了， git worktree add 不会复制它们，但 Worktree 可能需要这些文件才能正常运行，最典型的是 .env



## 进入

最直接的想法是：把进程的工作目录 chdir 到 Worktree 路径，后面 Agent 的所有文件操作自然就发生在 Worktree 里了，听起来很顺，但实际上选了另一条路，不动进程级 cwd，而是把 Worktree 路径记到会话状态里，让每次工具调用自己显式取 cwd

问题在于进程级cwd是全局的，也就是说是多个agent共享的cwd，但他们的worktree又是不一样的，任何一个组件调用 chdir，其他组件看到的 cwd 也会一起变化，容易互相干扰

所以后续 Agent 调用 Bash、Read、Write 这些工具时，工具自己从 currentSession.WorktreePath 取出路径，作为本次调用的 cwd 传给子进程或文件操作，进程 cwd 还在 originalCwd ，每次工具调用是 **显式声明"在 Worktree 里跑"** 的，换个人话讲就是告诉大模型虽然终端路径当前处在主仓库，但是实际上你处在worktree，你调用工具都是用worktree路径，系统不帮你翻译路径，而是通过 prompt 告诉大模型"你在 worktree 里"，让模型自己把父代理提到的路径映射到 worktree 路径





## 退出

SubAgent在执行完成后，会判断是否有修改或者commit，没有的话那就直接把当前worktree删除，因为这个subAgent的任务是探索or规划，不需要进行合并，而**后续的合并清理全权交给父Agent执行**，父Agent把各个worktree的修改合并的主文件中，若有冲突父Agent自己抉择保留哪一个或者进行怎样的修改，合并后进行worktree的清理

---

自动清理解决的是子 Agent 正常退出后的清理，但如果子 Agent 异常退出呢？进程崩溃、被用户强制终止，Worktree 会留在磁盘上成为孤儿，时间一长， .mewcode/worktrees/ 下会堆积大量无用目录

怎么区分哪些是该清理的临时 Worktree，哪些是用户手动创建的？靠命名模式，SubAgent 创建的 Worktree 用 agent-a 加 7 位随机 hex 命名（ a 是固定字面前缀，不是随机 hex 的一部分），比如 agent-a3f2b1c ，工作流创建的用 wf_ 前缀加固定格式 hex。用户通过 /worktree create my-feature 创建的名称不会匹配这些模式，永远不会被自动清理

```
1. 只清理临时 Worktree，即agent-a的还有wf_的
2. 跳过当前使用中和未过期的
3. 未提交的修改或新增 commit，也不删除
```





# AgentTeam

subAgent系统，子Agent在运行过程中不能进行任何的通信，只能在运行完毕后把结果传回给主Agent，且子Agent之间相互独立不知道对方的存在，最重要的是，子Agent在完成任务后会立刻终结，相关的上下文无法再次使用，当我想继续完善这个工作时，就必须重新开启一个子Agent，这时就需要AgentTeam

Agent Team 接近网状结构，每个成员就是一个独立的BigCode，可以直接给其他队员发消息，这就意味着可以实现多Agent协作，而不是相互独立完成，且Agent有idle状态，不会执行完毕后立刻消除，可以继续调用

- SubAgent 适合明确的、一次性的子任务，帮我查一下这个函数的调用方，帮我写一下这个测试，任务边界清晰，不需要中间交流，做完拿结果就行。

- Agent Team 适合需要协作的、持续性的工作，重构这四个模块、从三个角度分析这个 bug、同时做 UX 评审和架构评审，任务之间有依赖或需要信息共享，Agent 之间需要直接沟通



## 数据结构

组建一个项目小组得有个组名，得知道谁是负责人，得有个花名册记录每个人的角色和状态，Agent Team的数据结构就是这三样东西的直接映射

```
AgentTeam:
    name: string                          // 团队名称
    leadAgentID: string                   // 谁是负责人
    members: []TeammateInfo               // 花名册
    configPath: string                    // 持久化位置
```

花名册里每个队员长这样：

```
TeammateInfo:
    name: string                    // 队员名称，由 lead 分配
    agentID: string                 // 对应的 Agent 实例 ID
    agentType: string               // 使用的 Agent 定义
    model: string                   // 模型，可覆盖
    worktreePath: string            // 所在的 Worktree 路径
    backendType: "tmux" | "iterm2" | "in-process"  // 执行后端
    isActive: bool?                 // 活跃状态，没有墓碑状态，因为真的死亡可以直接删除
    planModeRequired: bool          // 是否需要 Lead 审批，队员在执行任何修改操作前，必须先提交计划给 Lead 审批通过才能动手
```

团队模式引入了**独立的顶层工具** ，TeamCreate负责创建团队，Agent工具的team_name参数负责往已有团队里spawn队员，两者配合，职责清晰，若不需要加入团队，那么Agent工具的teamname参数也不需要填写

对应的还有一个TeamDelete工具，负责团队的清理和销毁



## 执行方式

有三种执行终端的方式

1. Tmux终端：linux和mac可用
2. iTerm2终端：mac独有
3. In-process终端：当不能使用tmux和iterm2时，就使用in-process

tmux和iterm2的好处是完全隔离。每个队员是独立进程，一个崩溃不影响其他，生命周期不依赖 Lead，因为是独立的 CLI 实例，可以理解为不同的终端又启动了一个agent实例，和leader毫无关系，Pane队员拥有 Agent 工具，可以自己spawn子 Agent，同步或后台都行，但有一个硬限制：所有队员的 team_name 参数被屏蔽， **队员不能 spawn 其他队员** ，只有 Lead 在 Coordinator Mode 下才能往团队里加人，防止队员自行扩张团队导致混乱

In-process 后端更轻量，启动快，不依赖外部工具，但限制也更多，队员的生命周期绑定在 Lead 身上，Lead 退出，所有 in-process 队员一起退出

检测使用哪个后端只看四件事，按优先级走：

1. 先看是否已经在 tmux 里，如果是就直接用 tmux，哪怕是从 iTerm2 里开的 tmux 也一样
2. 不在 tmux 里就看是不是在 iTerm2 里，是的话用 iTerm2 原生 pane
3. 不在 iTerm2 就看本地有没有装 tmux 二进制，装了就拉一个外部 tmux session
4. 三个 Pane 选项都不满足，最后落到 in-process

换句话说 **in-process 是兜底选项，只要环境支持 Pane 后端，系统就会优先用 Pane，没有 Pane 才会静默退到 in-process**，这里没有专门的「非交互模式」分支，也没有「Pane spawn 失败再切 in-process」的运行时回退分支，所有选择都在 spawn 开始之前由 detectBackend 一次性决定，如果你看到 in-process 后端被启用而又不希望这样，处理办法只有一个：在 Pane 工具链层面把 tmux 装上，或者把当前会话切到 iTerm2 里再开



## TeamTool

团队模式下的agent除了干活的Tool还有一组协作的Tool

```
IN_PROCESS_TEAMMATE_ALLOWED_TOOLS = [
    TaskCreate,     // 创建新任务
    TaskGet,        // 查看任务详情
    TaskList,       // 列出所有任务
    TaskUpdate,     // 更新任务状态，含 addBlocks/addBlockedBy 依赖字段
    SendMessage,    // 给其他队员发消息
]
```

其中 TaskCreate / TaskGet / TaskList / TaskUpdate 是共享任务工具，它们提供团队级任务管理能力（创建、查看、列举、更新），SendMessage它让队员之间有了直接通信的能力，to参数支持两种寻址方式：“*”广播还有指定agent_id或者agent_name，上面的工具是仅当创建Team的时候才会注入给SubAgent，一般的SubAgent不会注入这五个工具



## 通信方式

使用mailBox通信，每个Agent都有自己的信箱，当AgentLoop开始时亦或者处于Idle状态时，会去查看信箱，若有消息则加入到上下文中

每个收件箱单独配一个 lock file，写之前先用 O_CREATE | O_EXCL 抢锁，抢不到就按 5 到 100 毫秒随机抖动重试，最多重试 10 次再放弃，避免雪崩；超过 10 秒还没释放的锁会被认作 stale 直接清掉，防止某个崩溃的进程留下死锁，拿到锁后整文件读出来，改完整文件写回去，不做追加，写入走 os.WriteFile 的原子替换，in-process 和 Pane 后端共用同一套机制，所以哪怕队员都跑在同一进程内，goroutine 之间的并发也由文件锁串起来，不需要额外的内存锁

```
SendMessage(to="bob",
    summary="接口签名变更通知",
    message="接口 Authenticate() 的签名改了，多了一个 ctx 参数")
```

**冲突预防**，多个队员并行修改代码，合并冲突是最大的风险，Agent Team 在三个层面预防冲突：

1. Worktree 隔离，每个队员在自己的 Worktree 里工作，工作过程中不会互相干扰
2. 任务拆分，Lead 在分解任务时尽量按文件边界切分，让不同队员修改不同的文件
3. LLM 驱动的智能合并，收敛阶段 Lead 用 Bash 执行 git merge，如果遇到冲突就用 ReadFile 检查冲突标记，自己判断怎么解决，Lead 像人类开发者一样操作 git，只是更快，大部分机械性冲突 Lead 能自己搞定，涉及逻辑矛盾的冲突才回滚上报用户



## Idle机制

实际工作中，事情不总是一条直线走到底的，队员完成任务后，Lead 可能发现还需要补一个测试，或者用户临时改了需求，这时候重新 spawn 一个新队员太浪费了，新队员没有之前的上下文，得从头了解情况

所以 Agent Team 设计了一套空闲与续写机制，让队员可以停下来、再被唤醒继续工作，队员的 runToCompletion 结束时，意味着这个队员认为自己的工作全部做完了，自动进入Idle状态，并不会直接消亡，而是最终由主Agent认为任务完毕后进行终结，队员空闲后，可以被其余Agent使用SendMessage向它发送新指令唤醒

现在的Idle机制运行有以下的几个规则：

1. SendMessage发送的信息，是直接加入到上下文而后开始新的AgentLoop，而不是等到用户输入随着一起发送过去，这样才能实现整个Team的自动化，不管是队员还是队长
2. 当TeamCreate后，会有个Team标识表示为True，这时在等待输入的时候，就会去查看邮箱是否有消息，有就加入到上下文发送，当TeamDelete后才置为False
3. 当队员的AgentLoop结束后，会进入Idle状态，直至有新消息到来否则一直处于Idle状态
4. 队员会一直处于Idle状态，直至主Agent的终结，当全部队员都处于Idle状态时，主Agent才能进行TeamDelete进行后续的合并清理工作，当有一个队员进入Idle时，会自动的向队长SendMessage，且这个SendMessage里面会添加当前队员的情况，这样能提醒队长是否要进行后续的工作，这时的**WorkTree清理就不是一个turn结束时清理**，而是TeamDelete后才触发清理，所以WorkTree就分为了两种情况，而不是单单的一种

也就是说现在TeamDelete才是真正Team退出的唯一方式，而且他不是一个简单的清理操作，而是一整套的清理协议，由此来关闭各个成员，但是需要注意的是，WorkTree的合并并不是由TeamDelete执行的，TeamDelete更多的是判断并关闭成员，后续有关的WorkTree的操作还必须由队长进行，这样情况复杂需要动态规划，没办法使用一个统一规则进行判断，所以说**TeamDelete只是关闭协议，并不是合并工具**，它只能负责关闭 Team 成员和清理 Team 运行资源

这样看下来生命周期是Idle->Running->Terminating->Deleted



## 流程

**创建**：第一步是建团队，创建 team.json 配置文件，检测执行后端，把 Lead 自己注册进去

**分解**：团队建好了，Lead 开始拆任务这一步是 Lead 作为 LLM 自己决定的，在创建成员时把任务颁布出去

**执行**：队员派出去之后，每个队员就是一个普通的 Agent 实例，根据Lead给的提示词进行任务的执行，提示词也要求执行完毕后add和commit，不然后续lead合并不到队员的修改

**收敛**：当队员干完活后会处于Idle状态，当全部队员都处于Idle状态时，lead就可以关闭整个Team了

**清理**：Team关闭完后，由Lead进行最后的合并以及清理操作











