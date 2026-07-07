# 上下文

## System_prompt

一个生产级的System_prompt至少包含两个部分，一个是静态的还有一个是动态的

---

静态部分是每个会话都不会改变，是最基本的约束还是运行规则，他大致包含七个方面

1. 角色设定：模型在做决策时，以什么身份自居，功能是什么，**角色设定越模糊，模型越倾向于「什么都试试」。角色越聚焦，模型的行为越可预测**
2. 行为准则：模型该怎么跟用户沟通， LLM 的默认输出风格是尽可能详细和完整，在对话场景下这是优点，但在 Agent 场景下是缺点，首先是coding本来信息就多我们只需要注意关键信息，其次token都是钱，所以我们需要**模型尽可能的简略**
3. 工具使用指南：模型该怎么选工具、怎么用工具，你可能认为工具的 JSON Schema 里已经定义了参数和说明，模型看了就知道怎么用，但是还远远不够，比如读数据模型可能会使用bash cat，但我们希望他使用readFile，这里就需要再提示词中说明，且还要强调并行执行，否则模型可能一次仅调用一个工具
4. 代码质量规范：模型写出来的代码应该长什么样，比如模型喜欢写注释，但是他写的注释往往都是我们不喜欢的，不符合我们阅读习惯的，所以通常让模型不写注释，若要写也是用户指定
5. 安全边界：在 Prompt 层面划出模型不能碰的红线，比如破坏性操作，不要引入安全漏洞，但这里只是**软约束**，后续工具的权限系统那会有个硬约束。两层互补。Prompt 安全边界在前面「劝」模型不做危险的事，权限系统在后面「拦」模型真的要做危险的事。大多数情况下前面那层就够了，模型看到指令就知道不该这么做。但安全不能靠大多数情况，所以后面还要有一道硬防线。
6. 任务执行模式：面对不同类型的任务，Agent 的策略应该有什么不同，bug修复和新功能的添加流程是不一样的，agent需要确认后再进行
7. 输出风格：模型的回复应该长什么样，比如少用emoji，引用代码时用 file_path:line_number 格式，让用户能直接跳转等

---

动态部分就是和环境有关的，比如工作目录、操作系统、当前时间、Git 状态等





## 环境段落

在System_prompt最后加入的环境部分，是简略的环境状态，后续还需要加入详细的环境状态，但由于一般很长，所以就不放入System_prompt中了，因为会降低模型的注意力，所以就把**相对不那么重要的环境部分放在提示词之后，也就是第一条UserMessage**，所以还会参与到compact

环境段落包括下面这些部分：

1. 基础环境：工作目录、OS、当前时间
2. Agent目录：所有可用子 Agent 的类型和描述
3. Skill 目录：所有可用 Skill 的名称和描述





## 提示词设计

提示词的设计也是门学问，不是随随便便就行的，需要有四点遵循

1. Prompt过长：这样会导致中间指令被忽略，解决方法是重要部分放在首位
2. 指令冲突：由于提示词的来源是多处，来源之间可能会有冲突，导致行为不可预测，解决方法是明确优先级，比如项目指令文件 > System_prompt
3. 负面堆砌：越是说“不要干什么”，模型就越可能干什么，修改为正面指令，比如告诉模型应该怎么做
4. 只在一处说：某些指令只在一处说，模型可能会不遵守，但是多处重复，模型就会记得更加的清楚，比如工具的描述和System_prompt中都强调





# Compact

## SNIP

即直接删除最久远的几个Message，一刀切，比较极端的做法



## 工具压缩/microcompact

经过统计，一个会话中，大约有85%都是tool_result，特别是读各种文件，所以说可以先对tool_result进行单独的处理——微创手术，而不是一上来就传统大压缩脱胎换骨，这样不仅快影响还更小

---

工具压缩有两个模式，第一个是**时间超时模式**，第二个是**工具忽略模式**，在讲这两个模式之前有一个概率要讲清楚，就是**可压缩工具**，这类工具都是读工具，而且大内容返回大概率都是在这些工具中，比如一些ls，bash等，这两个模式都是针对可压缩工具的，而且他不在乎这些工具的返回值是大还是小，只要是这些工具的返回结果，那都是可压缩的

```ts
const COMPACTABLE_TOOLS = new Set(['Read',         ← 读文件（最常见的大结果来源）
  'Bash',         ← Shell 命令输出（可能非常大）
  'Grep',
  'Glob',
  'WebSearch',
  'WebFetch',
  'FileEdit',
  'FileWrite',
])      
```

假如昨晚的对话我今早要重新开始对话，这时候缓存早就不命中了，于是就会开启时间超时模式，由于缓存不命中而且对话通常挺多的，为了冷启动就会把老记录的可压缩工具替换成[Old tool result content cleared]，只保留最近的几次可压缩工具调用K，这个K由Agent的一个变量制定比如5，时间超时模式是为了解决冷启动缓存不命中的问题

而工作忽略模式就是缓存还在，为了减少上下文且保持缓存命中而设计的，实现方式就是告知模型api忽略这个tool_call的返回，这时上下文改变了但是缓存还是命中，需要注意的是，工具忽略模式不会修改message上下文，只是在message添加消息告知模型api忽略哪个

这两种工具压缩都是有条件触发，比如说**有可压缩工具才会触发**，当没有压缩工具的时候就不会触发，而且这两个工具只能触发一个，优先级是先判断时间超时模式，触发直接返回，不触发那就判断工具忽略模式，还是不触发那就不进行工具压缩这一步了，直接到下一个流程

> 因为有artifact机制，所以说上下文中不会存在特别大的Tool_result，所以这里就不进行Tool_result大小判断了，统一进行压缩



**在这里我们只需要实现时间超时模式，工具忽略模式我们也保留一个方法接口，但是这个接口是不做任何处理的原样返回，只是为了最大程度的复现cc而已**







## 快速压缩

快速压缩需要用到一个核心文件summary.md，这个文件就是会话绝大部分的总结，这个文件也是调用大模型得到的，只有在达到阈值后才会更新文件

1. 初始化阈值：初始化阈值：context token 达到最小值（默认 10k）
2. 更新阈值：距上次提取增长达到最小值（默认 5k）
3. 满足其一：工具调用数达到阈值（默认 3）|| 或最近一轮 assistant 没有 tool call（自然断点）

当压缩的时候，模型会输入当前的summary还有增量消息让其压缩

> 这样的设计的好处也是为了让记忆的压缩无感知，所以才取名为快速压缩，若是真到了一定限度才开始压缩，那庞大的上下文用户需要等待很久，但这样也是有不少坏处，这个快速压缩也不一定用的上，反而白白浪费了token



快速压缩还需要考虑**压缩一致性**的问题，下面是他进行的操作：

1. 工具对齐，若只保留tool_call但删除了tool_result，或者有tool_result没有tool_call，这样的消息不完整
2. 思维链保存，确保 assistant 消息中的thinking块不会在压缩边界处被意外切断，保证逻辑链条的完整性
3. 图像剥离，在进行摘要压缩时，系统会剔除历史中的图像和大型二进制附件（用文本标记如[image]代替），以显著降低 Token 消耗

> 对于压缩一致性，按理来讲只要以用户模型一问一答为单位，就可以很好的保证，但是cc在接受消息的时候特殊处理了，导致模型的回答并不是连续的
>
> 一般情况下模型回答的字典中只有一个消息，而用户发送的字典可以有多个消息，但是claude api不一样，他会在一个字典中塞入多条信息，这样在message_history中自然也会有多条assistant消息，这些消息的uuid不同，但是id是一样，标识着是同一个回复，对于用户其实也是这样，用户一个字典的多条消息id也是同样的
>
> ```text
> content: [
> { type: "thinking", thinking: "让我想想怎么解决..." },
> { type: "tool_use", id: "toolu_1", name: "read", input: {...} },
> { type: "tool_use", id: "toolu_2", name: "grep", input: {...} }]
> ```



下面是进行快速压缩的整体流程：

1. 找到压缩上限，通常就是上一次压缩的标记那，若是第一次压缩那就是第一条消息
2. 找到压缩下限，下限并不是最新一条消息，而是要有一个保留段，这个区域是不能被压缩的，就是最新的那几个消息，保留段选取看token的数量以及工具调用的次数，从后往前一条消息一条消息的看，直至满足保留段要求
3. 拓展保留段，前面只是满足了保留段内容大小的要求，但是语义要求还没有满足，就要进行压缩一致性的修复
4. 剩下前面的区域就是压缩区域，后续会把当前的summary.md以及压缩区域给大模型让其进行压缩

其中快速压缩和传统大压缩记为auto_compact，这两个是二选一的操作，当快速压缩达标时就不会进入传统大压缩，当快速压缩不达标时就会进入传统大压缩



**这个快速压缩太复杂了，BigCode不给予实现，还是保留一个接口不做任何的实现，原样返回**







## CONTEXT_COLLAPSE

这个就是根据section从前往后压缩，按照group的压缩

从他的工作机制可以看出来是跟auto_compact是相互冲突的，auto_compact的触发时机是93%，所以开启了CONTEXT_COLLAPSE的话，auto_compact永远不会触发

    group 包含大量 tool_result（FileRead, Grep 等）→ 高优先折叠
      原因：内容大，模型已经"消化"过了
    group 只有 assistant text + 无 tool_use → 低优先折叠
      原因：文本小，且可能包含重要结论
    group 包含活跃的 tool_use（未完成）→ 绝对不折叠
      原因：工具还在执行中
    group 是最近 N 轮 → 绝对不折叠
      原因：保留最近上下文
      
    section_1: [user: "帮我写个API",
                assistant(id=1): tool_use:Read,
                user: tool_result:500行,
                assistant(id=1): tool_use:Edit,
                user: tool_result:"编辑成功"]
    
    section_2: [assistant(id=2): "已完成修改",
                user: "继续加个路由"]
    
    section_3: [assistant(id=3): tool_use:Write,
                user: tool_result:"写入成功"]



Context_collapse的关键是找到可以被压缩的group，首先拿到发送给模型api的context，里面的每一条消息都是一个Message

1. 保留最近的n个消息不进行压缩，这n个消息是被保护的
2. 消息先按工具完整性分组，每个 tool_call ID 都有对应 tool_result，每个 tool_result ID 都有对应 tool_call，因此不能只折叠 call 而留下 result，也不能只折叠 result。
3. 绝对不能折叠的group有System消息、context_summary（已经是context_collapse过的不会再次进行）、未闭合工具调用（调用了还没拿到结果）、孤立工具结果（有结果但是没有找到调用记录）、已折叠消息、最近尾部



大致流程就是先标记最近的几个消息是保护的，然后从前往后遍历Messages，得到一个安全group就调用大模型进行压缩，若压缩后的token数量达标那就退出，若还是不达标那就往后继续找下一个安全group进行压缩





## 传统大压缩

就是让大模型进行总结，不过最后注入到上下文的不仅仅是得到的总结，需要的内容如下

1. 大模型总结
2. 最近的k个文件
3. 最近的n次对话（tool_call和tool_result完整）
4. 完整的保存记录，让模型需要时去阅读

这四个东西放在一个对话里面给大模型，提供更多的信息给其后面的工作





## 上下文压缩

cc的上下文压缩总体有五步，如何实现的见 `Context系统.CompactRecordMessage`

1. SNIP 预裁剪：先判断是否启用 snip，若启用，则从上次压缩边界后的历史中裁掉最旧的一部分对话（按 snip 策略），先做一次快速降载

  2. MICROCOMPACT 轻量压缩：若上下文仍未达标，则尝试 microcompact，microcompact 两种模式互斥：

     - 命中时间触发模式时，不再执行 cached 模式

     - 若时间模式未命中，再尝试 cached 模式

     - 两者都不满足则本步不生效（no-op）
  3. CONTEXT_COLLAPSE 语义折叠：若仍未达标，则进入 context_collapse，它会把语义上相关的多轮对话折叠为结构化 section，用摘要块替换原始冗长片段，尽量保留信息密度，若语义折叠开启了那么也不会进入下面的auto_compact
4. 快速压缩：若还不达标，触发真正压缩的快速路径：读取 summary.md（session memory）作为压缩摘要，并拼接最近需保留的对话与必要附件，构建新的压缩后上下文
5. 传统大压缩：若快速压缩仍不达标，则进入传统大压缩：把当前上下文交给模型做完整总结压缩，这一步最重、耗时最长。流程就差不多是fork了个Agent进行传统大压缩，这么做也是为了缓存命中

> 由于前面做了很多的操作，cc的传统大压缩也很简单，就是找到上次压缩后的信息，把至此之后的信息全部送入模型让其总结，没有分块送入
>
> 其中快速压缩和传统大压缩记为auto_compact，这两个是二选一操作，当快速压缩达标时就不会进入传统大压缩，当快速压缩不达标时就会进入传统大压缩

---

传统大压缩的提示词也是有讲究的，他需要让模型从这九个角度去总结，且还有一个很关键的点，就是**禁止工具调用**，若这时模型进行了工具调用将会直接影响后续操作的进行，有的比较绝直接不传工具，但是cc只是在提示词上进行了约束，所以这里也是提示词进行约束，前后说两遍让约束更强些

```
1. 主要请求和意图        用户到底想做什么
2. 关键技术概念          讨论过的重要技术点
3. 文件和代码段          涉及哪些文件，关键代码片段要保留
4. 错误和修复            遇到了什么错，怎么解决的
5. 问题解决过程          解决问题的思路和方法
6. 所有用户消息          用户说过的所有非工具结果的话（原文保留！）
7. 待办任务              还没完成的事
8. 当前工作              最近在做什么（要最详细）
9. 可能的下一步          接下来打算做什么
```





## 压缩时机

触发压缩都需要有一个触发时机，就比如传统大压缩，假设模型的上下文限制是100m，但是我们需要预留出给大模型的总结空间，设定为10m，但是还需要有安全容量，设定为5m，也就是说当上下文窗口达到85m就要触发压缩

一次问答的顺序是先判断是否触发压缩->发送消息给大模型，所以说安全容量的是预防下次问答后上下文超过了80m，这时若再compact就可能会失败，所以这个安全容量是预估一次问答（用户输入+模型输出）最大的容量，只有算上安全容量整个上下文才能处于安全时刻，否则压缩失败就只能采用snap或者人工处理等极端手段；此外这个安全容量也把token估计误差算在里面了，计算当前上下文token的做法是锚定上一次真实的 API usage（input、cache_read、cache_creation、output 这几项加起来），那是 Anthropic 返回的精确值，只有这次 usage 之后新增的那一小段消息，才用字符数除以 3.5 到 4 来增量估算，也就是说，整段历史的绝大部分都是精确的，估算误差只发生在最后那一小段增量上

由于压缩分为了多层，各层之间的触发阈值设计如下，这个B就是传统大压缩的阈值：

- SNIP：65% × B
- MICRO：75% × B
- COLLAPSE：85% × B
- FAST：93% × B
- FULL：100% × B





# 记忆系统

当前项目的记忆分为了两层，分别是工作记忆还有长期记忆，工作记忆就是当前会话的上下文记忆，而长期记忆是持久化保存在磁盘可以后续读取出来的记忆，长期记忆分为了三个：

1. 会话持久化：即把每个会话的记忆持久化保存到本地，关闭会话后可使用resume再次恢复
2. 项目指令文件：预先写好的项目知识和编码规范
3. 自动记忆：Agent 在对话中自动积累的经验，比如你的编码偏好、项目的技术细节





## 会话持久化

使用**JSONL格式**保存会话，可能会有别的选择比如：

- SQLite 之类的嵌入式数据库确实功能强大，但它引入了额外的依赖，BigCode是一个命令行工具，理想状态下编译出来一个二进制文件，丢到任何机器上就能跑，不依赖任何运行，而且对于会话记录的场景，关系查询能力完全用不上，杀鸡用牛刀
- 普通JSON是把整个数组序列化成一个文件，要追加一条消息，你得：读取整个文件，解析成数组，往数组里追加一个元素，再把整个数组序列化写回文件。当会话有几百条消息时，每追加一条都要读写整个文件，效率很低。更严重的问题是：如果程序在写文件的过程中崩溃了（比如被强制杀掉），文件可能只写了一半，变成一个不合法的 JSON，整个会话数据就全坏了

对于jsonl格式的数据，有以下这几个优点，这些特性天然适合 Agent 的工作模式：每产生一条消息就写一行，流式写入，实时持久化

1. 追加写入：每条新消息直接追加到文件末尾，一行搞定，不需要读取和重写整个文件，性能是 O(1) 而不是 O(n)
2. 崩溃安全：即使程序中途崩溃，已经写入的完整行不会受影响。最坏的情况是最后一行不完整，恢复时跳过那一行就好，前面的消息全部完好
3. 增量加载：恢复时逐行读取，遇到解析错误的行跳过继续，不会因为一行坏数据就丢掉整个会话
4. 简单轻便：不需要额外的依赖，直接可以保存

---



使用resume恢复所需的文件就是这个JSONL文件，他保存着所有当前会话的信息，需要保存的东西有两类，通过type字段用于区分

1. **<span style="color:red;">Message列表</span>**：之所以保存Message列表而不是发送给api的消息，这是因为**api消息本就是Message列表的一个子集**，可以通过normal_for_api得到，所以就用于保存信息更丰富的Message，在cc中UI也是通过Message列表渲染得到的，所以就保存Message既可以保证api消息不丢失，也可以根据Message重新渲染回之前的UI界面
2. **<span style="color:red;">元数据</span>**：agent在运行过程的自身属性，比如当前处于哪一个权限状态，在会话初始化时也会大量的初始化元数据，在随后的运行中的改变也会追加到JSONL文件中，以此来保证读到最新的元数据

此外还有一点需要注意的，由于JSONL文件是追加的，所以在Message的过程中绝大部分也是追加的，当有修改旧记录的情况时也是以追加的方式进入JSONL并不会去修改JSONL之前的日志（主要发生在出现compact的时候），这也意味着**JSONL和Message并不是一一对应的，但是JSONL表达的语义和Message是绝对一致的，JSONL分析后得到的有效列表就是当前应恢复的Message视图**，尽管可能有些地方有些许的不一致，但是得到的api消息还有渲染出来的UI界面和之前是语义一致的

> 在BigCode项目中为了方便，所有的compact操作都是使用Message追加的方式实现的，所以说只要把JSONL中的元数据去掉，就是Message列表本尊

---



会话恢复的流程如下：

1. 逐行读取JSONL文件，跳过坏行，若是元数据则修改配置，若是Message消息就加入Message列表，若是修改记录就修改Message列表（当前BigCode没有实现这个，前面有说），最终得到一个完整的元数据配置还有完整的Message列表
2. 验证链路的完整性，每个工具调用有结果，若出现异常则截断Message至“所有工具调用都有结果的位置”，且会移除孤儿 thinking
3. 插入时间跨度提示 ，如果距离上次活跃超过 24 小时，在对话中插入一条消息提醒Agent：上次会话是什么时候，中间可能有代码变更，建议重新读取相关文件，这能有效避免 Agent 拿着过期的文件内容做决策









## 项目指令文件

项目指令文件的作用是告知agent预先需要知道的知识，他是一个多层级的指令文件

1. 项目根目录/BIGCODE.md（最高优先级）
2. 项目根目录/.bigcode/BIGCODE.md
3. ~/.bigcode/BIGCODE.md（个人偏好）

多个文件的内容会被拼接在一起，后加载的不会覆盖前面的，而是用分隔线连接，高优先级的内容排在后面，因为LLM对prompt后面的内容通常更为重视，排在后面意味着在有冲突时优先被遵循

---

当项目变大之后，把所有指令塞在一个 BIGCODE.md 里会变得很臃肿，比如一个微服务项目，每个服务的编码规范可能不一样，API 网关模块和支付模块的注意事项也完全不同，这时就可以使用@include 指令解决这个问题，在 BIGCODE.md 中引用其他文件的内容

BigCode在加载 BIGCODE.md 时，会把 @include 行替换为被引用文件的完整内容。这样你可以把不同模块的说明分散到各自的目录下，BIGCODE.md 只做一个「汇总入口」，处理 @include 的核心逻辑是逐行扫描内容，遇到 @include 行就解析路径、读取文件、替换原行，如果被引用的文件里还有 @include ，递归处理，但递归引入了两个安全风险

- 路径越界，@include 路径必须在项目目录内，越界的直接拦截，文件不存在时也不报错，只是插入一条 HTML 注释标记，然后继续处理后面的内容
- 无限递归，最多 5 层，超过就停止

```
# 项目说明
@include ./docs/architecture.md
@include ./docs/coding-style.md
@include ./internal/handler/README.md
```





## 自动记忆

自动记忆系统就是解决这个问题的是，Agent 在对话过程中自动识别值得记住的信息，分类存储，在后续会话中自动加载，比如说我跟Agent说以后不要用tab，用四个空格，这时agent就会记住并写到一个记忆文件里面

自动记忆分有四类，如下

1. 用户偏好：用户的个人编码习惯和风格要求，比如「我喜欢简洁的代码风格」「不要用 tab」「回复尽量用中文」
2. 纠正反馈：用户明确指出 Agent 的输出有问题并给出正确做法，比如「这个函数名不好，改成 ProcessOrder」「这里应该用互斥锁不是消息通道」，这类记忆是关于"用户怎么纠错"的——同一个人在不同项目里大概率会做出类似的纠正
3. 项目知识：关于当前项目的具体技术信息，比如「部署脚本在 scripts/ 目录」「用 GitHub Actions 做 CI」「数据库是 PostgreSQL 15」
4. 参考信息：外部链接和资料，比如「API 文档在 [https://docs.example.com](https://docs.example.com/)」「设计文档在 Confluence 的某个页面」

这四类又可以分为两组

- 用户偏好和纠正反馈是关于"人"的，任何项目都可以通用，所以存到用户级目录（ ~/.bigcode/memory/ ）
- 项目知识和参考信息是关于"项目"的，仅适用于一个项目，所以存到项目级目录（ <项目根>/.bigcode/memory/ ）

---

自动记忆文件也是使用md格式保存，且每个记忆都是一个单独的文件，在记忆目录下有两类文件，一个是索引文件，还有一个就是记忆文件，所以大致结构是：每条记忆是一个独立的 .md 文件，再用一个 MEMORY.md 索引文件把它们串起来

```
.bigcode/memory/
  MEMORY.md             # 索引文件（注入到 messages）
  user-prefers-any.md   # 每条记忆一个文件
  feedback-testing.md
  project-deadline.md
```

之所以**每个记忆都是一个记忆文件**，因为每条记忆可以独立增删改，不需要编辑一个大文件。删除一条记忆就是删一个文件，更新一条就是改一个文件，不会干扰其他记忆，每个记忆文件有 YAML frontmatter 描述元信息：

```
---
name: user-prefers-any
description: 用户偏好使用 any 而非 interface{}
type: feedback
---

用户明确要求使用 any 替代 interface{}。
**Why:** 现代 Go 语法更简洁
**How to apply:** 所有新写的泛型代码用 any
```

**MEMORY.md 索引文件只存指针**，每行一条，格式简洁:

```
- [偏好 any 语法](user-prefers-any.md) — 用户要求用 any 替代 interface{}
- [项目用 golang-migrate](project-migration-tool.md) — 数据库迁移工具选型
```

**最终注入的是索引文件不是每个记忆文件**，也就是说，会分别取个人记忆索引文件还有项目记忆索引文件，拼接得到最终注入文件。且记忆文件的注入是在项目指令文件之后注入的

**索引文件注入到 messages 时有上限**，最多 200 行或 25KB，超了会截断并附加警告，这防止记忆太多时撑爆上下文

---

Agent 不需要逐字逐句地检测记忆。合适的时机是**每轮 Agent Loop 结束后** ，模型给出最终回复、不再调用工具的那个时刻，这时候在后台异步回顾本轮对话，看看有没有值得记住的东西，异步执行不阻塞用户的下一轮输入，用户可以立刻开始新的对话

提取的过程通过一次独立的 LLM 调用完成。系统把 MEMORY.md 索引和所有现有记忆文件的摘要清单发给模型，连同最近一轮对话，让它分析对话、按四个类别决定是否需要创建新记忆、更新已有记忆、或删除过时记忆：

```
memoryExtractionPrompt = """
下面是当前的记忆目录清单和最近一轮对话。
分析对话，提取值得长期记忆的信息。

操作：
- 创建新记忆文件（写 frontmatter + 正文，更新 MEMORY.md 索引）
- 更新已有记忆文件（如果信息有变化）
- 删除过时记忆文件（同时从 MEMORY.md 移除指针）

分类：user / feedback / project / reference
已有相同含义的记忆不要重复创建。
没有值得记忆的内容就什么都不做。
"""
```







# Context系统

整个上下文系统都是围绕着Message设计的，在设计Message时要考虑到整体的流程，比如JSONL持久化，compact压缩等等，在BigCode的设计中就是Message是绝对追加的，不会修改删除已经添加的消息，所以有一个方法专门用于添加消息进Message，流程是先持久化到文件中，而后再添加到内存里



## Message

消息类型一共有下面八种

1. SystemPromptMessage：系统提示词
2. UserMessage：用户消息，用于存放一组发送给agent消息，可以有Text、ToolResult
3. AssistantMessage：模型消息，用于存放agent返回的消息，可以有Text、Thinking、ToolUse，外加其他字段比如model/stop_reason/usage
4. SystemMessage：系统消息，即本地运行时/界面状态消息，比如权限状态切换、API 错误/重试提示等，主要的除了用户输入、工具调用以及模型输出外的主要UI显示就是靠这个系统消息，且通常来说时不加入到api里面的，但是有的agent比如cc、codex会把一些特殊的转化为user消息加入，比如输出一半用户人为中断了就会把这个中断事件加入到api消息中，当前项目为了简便就不注入了
5. AttachmentMessage：附件消息，整个agent系统产生的辅助消息，比如plan mode的进入退出，hook消息的注入都是以AttachmentMessage消息的形式存在的，但是后续还是要转化为user消息，且转化前还有一个附件上升的过程
6. CompactRecordMessage：压缩记录的追加，只要产生了compact都会用这个Message用于表达，是一个replay规则，根据这个replay规则可以得到token量更少的ContextSummaryMessage
7. ContextSummaryMessage：compact_replay 之后生成的“投影消息”，根据CompactRecordMessage产生
8. ApiMessage：经过 normalize_messages_for_api后得到的API投影视图，Message是内部事实源，ApiMessage是发送给api的格式

其实不难看出，真正在Message中存在的类型只有前六种



## AttachmentMessage

Attachment是系统在运行时产生的辅助信息，比如hook注入的消息，plan mode进入退出的消息以及todo reminder等等，都是要注入的上下文中的，而SystemMessage是系统消息95%都是不注入到上下文当中的，有个字段可以控制是否注入

Attachment在内部Context是以AttachmentMessage形式存在的，在normalize_for_api时会转化为UserMessage作为User消息注入到上下文中

---



还有一点需要注意的是，**AttachmentMessage不是实时注入的**，而是在确认发送给api后临时构建的，就比如说当一个Hook产生了个Attachment，他并不是立刻就把这个Attachment注入到Message中，而是把产生的这个Message放在Hook的缓冲区，后续在构建发送给api的消息时，会去所有可能产生附件的地方收集，收集完后也不是立刻注入，而是等待compact阶段过了后才注入，这么设计是因为**AttachmentMessage当前更像是“本次请求前动态投影出来的上下文”**，不是长期事实源，很多都是**由当前运行时状态派生出来的**，比如说进入plan mode，这是通过检测plan这个字段发生变化了注入，而不是用户/plan了就注入，若这时取消了那岂不是要再注入个取消，这样会引入无用Attachment影响模型注意力

AttachmentMessage在BigCode的设计中是，在发送给模型api前开始构建，而后注入到Message中，也就是说在apply_tool_result_budget前注入的，紧随的下一步就是apply_tool_result_budget



---

附件在normalize_messages_for_api转化为User消息时有一个特殊的地方，就是附件上升，这个附件上升是让Attachment信息上升到tool_result或者AssistantMessage下面，从最新的消息开始往旧消息方向遍历，也就是说：

- 发送给api的消息中，若还在AgentLoop中间时，那Attachment是会跟在tool_result后面发送给模型的，也就是作为工具执行结果的补充
- 当是AgentLoop的第一轮发送时，UserMessage就是紧跟在Attachment后面的，先让模型明白上下文变化再去看用户的消息

AttachmentMessage转化为UserMessage时会被<system-reminder>标签包裹，用以和真正的User消息区分 



## 压缩实现

上下文的压缩由CompactRecordMessage和ContextSummaryMessage实现， 他们是一对“事实记录”和“投影视图”的关系，通过apply_context_compact后可以实现转换

---

CompactRecordMessage是compact的replay规则，表示在某个时间点，系统对哪些历史消息做了一次 compact，这些消息被什么 summary 替代，这次 compact 覆盖了哪些 message_id，是否取代了之前的 compact record，它本身不是发给 API 的内容，而是一条“压缩规则记录”

它解决的是持久化问题，因为JSONL不能回头修改旧消息，所以compact不能删除修改旧消息，只能追加一条CompactRecordMessage告诉系统，哪些旧消息被如何替代

---

ContextSummaryMessage是运行时投影视图，它是在replay compact时临时生成的，是ContextSummaryMessage规则得到compact结果



### CompactRecordMessage

下面是CompactRecordMessage的专属字段

```
compact_type: CompactType                 # "snip" | "time_micro" | "collapse" | "auto"
covered_message_ids: list[str]            # 被 summary 替代/隐藏的原消息 uuids
superseded_record_ids: list[str]          # 被这个 record 取代的旧 compact record uuid
cleared_tool_use_ids: list[str]     	  # time_micro 用，表示哪些 tool_result 内容要清空
summary: str | None       				  # snip/collapse/auto 用，replay 成 ContextSummaryMessage
tokens_before: int						  # 生成这条 record 前的上下文 token 估算值
tokens_after: int						  # 生成这条 record 后的上下文 token 估算值
created_turn: int						  # 第几轮用户 turn
created_step: int					      # turn 里的第几次模型请求
```

---



对于snip/collapse/auto都是直接替换几个连续的Message，所以主要使用字段就是covered_message_ids还有summary，把summary作为ContextSummaryMessage的内容replay

而对于mircocompact是对工具返回进行compact，不直接修改对应的Message，所以他没有summary字段，因为他不产生ContextSummaryMessage，他是把tool_result替换成固定字段用于缩减工具的返回内容，所以它主要用的字段只有cleared_tool_use_ids

---



还有一个字段要专门说明下，就是superseded_record_ids，当出现多次compact，且有ContextSummaryMessage又要被压缩时就会出现这个字段，他的作用就是说明当前的CompactRecordMessage需要覆盖其他的CompactRecordMessage，这个superseded_record_ids就填被覆盖的CompactRecordMessage的id，下面是一个例子解释

```
u1 a1 u2 a2 compact_old u3 a3 compact_new u4

compact_old覆盖的是"u1", "a1", "u2", "a2"
compact_new覆盖的是"compact_old", "u3", "a3"

但compact_new在covered_message_ids写"compact_old"，而是把compact_old展开，在covered_message_ids写"u1", "a1", "u2", "a2"，"u3", "a3"，在superseded_record_ids写"compact_old"
```

其实换一个角度想，**superseded_record_ids是指哪些CompactRecordMessage被废弃了**，下面是消费superseded_record_ids的流程

1. 扫描出所有CompactRecordMessage放入到active records
2. 收集所有被别人supersede的record id
3. 从active records中过滤全部supersede_id，以此得到真正可用的CompactRecordMessage
4. 根据过滤得到的active records去进行CompactRecordMessage和ContextSummaryMessage的转化



## 压缩时机

压缩发生在apply_context_compact这个方法中，也就是说这个方法不仅仅实现CompactRecordMessage和ContextSummaryMessage转换，也实现了compact，其实把这两个放一块也是有原因的，下面是apply_context_compact的流程

1. working通过compact replay得到projected_messages
2. 计算token总数
3. 判断是否需要compact，不需要直接返回
4. 需要compact则进行compact，得到的CompactRecordMessage注入到Message还有apply_tool_result_budget后的working中，返回第一步直至不处罚compact

下面是token总数的计算规则，从中也可以明白为什么要把compact放在apply_context_compact中，因为token的计算目标是projected_messages，也可以看出若加上最近几条消息，那么system_prompt、tool_schemas、attachment还有user_message是无法被压缩的

```
tokens = projected_messages
         + system_prompt
         + tool_schemas
```



## 转化流程

下面是Message转化为最终发送给api格式的流程

1. 构建AttachmentMessage，注入到Message
2. apply_tool_result_budget，把大工具结果返回替换，得到working
3. apply_context_compact，把CompactRecordMessage替换为ContextSummaryMessage，得到projected_message
4. 对projected_message计算token，且以projected_message为基准，判断是否需要进行compact，若要进行compact，则把CompactRecordMessage注入回working，重新通过apply_context_compact计算得到最终projected_message，直至token数量达到预期
5. normalize_messages_for_api，进行附件上升，且把内部消息转成真正provider接收的API消息，经过这一步处理后只会有User和Assistant为role的消息
6. 发送给api



































