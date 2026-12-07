package kb

import (
	"fmt"
	"math/rand"
	"strings"
)

// EvalQuery is a labelled query for the retrieval benchmark. RelevantIDs is
// the document the query was derived from; Recall/MRR are measured against an
// exact kNN ground truth, while Hit@K uses these labels.
type EvalQuery struct {
	ID          string            `json:"id"`
	Text        string            `json:"text"`
	RelevantIDs []string          `json:"relevant_ids,omitempty"`
	Filter      map[string]string `json:"filter,omitempty"`
}

type categorySpec struct {
	Name     string
	Symptoms []string
	Causes   []string
	Actions  []string
}

var corpusCategories = []categorySpec{
	{
		Name:     "账号与登录",
		Symptoms: []string{"登录验证码一直收不到", "单点登录回调后白屏", "刷新令牌被频繁吊销", "成员邀请链接提示已过期"},
		Causes:   []string{"短信通道被运营商限流", "回调地址与备案域名不一致", "多端同时刷新触发令牌轮换", "邀请链接有效期默认只有 24 小时"},
		Actions:  []string{"切换备用短信通道并重放验证码", "校对 OAuth 回调白名单后重新授权", "保留最新刷新令牌并让其端重新登录", "重新生成邀请链接并延长有效期"},
	},
	{
		Name:     "支付与退款",
		Symptoms: []string{"支付成功但订单仍显示待付款", "退款申请长时间停在审核中", "优惠券抵扣金额与预期不符", "重复点击导致生成两笔支付单"},
		Causes:   []string{"支付回调被网关重试后乱序", "退款审批流缺少财务复核人", "优惠券叠加规则按单品而非整单计算", "前端按钮未做幂等锁"},
		Actions:  []string{"按支付流水号补写回调并人工对账", "补派财务复核人后重放审批任务", "按整单规则重算并补差价", "对重复支付单发起原路退款"},
	},
	{
		Name:     "订单与物流",
		Symptoms: []string{"订单拆包后物流单号重复", "跨境订单清关状态不同步", "仓库拣货完成但订单不发货", "退货入库后库存没有回补"},
		Causes:   []string{"拆包服务复用了父订单的运单号", "清关服务回调签名校验失败", "发货任务被人工挂起后未恢复", "退货单与入库单缺少关联键"},
		Actions:  []string{"重新生成子运单并同步承运商", "修复验签证书后补拉清关状态", "恢复挂起任务并重推发货", "按入库单补建库存流水"},
	},
	{
		Name:     "数据备份",
		Symptoms: []string{"全量备份任务连续超时", "备份文件恢复后缺少索引", "跨区域复制延迟持续升高", "备份保留策略没有清理旧快照"},
		Causes:   []string{"备份窗口与业务高峰重叠", "恢复脚本跳过了索引重建步骤", "跨区域专线带宽被打满", "生命周期规则的时间单位配置错误"},
		Actions:  []string{"把备份窗口移到凌晨并限速", "补跑索引重建并校验行数", "扩容专线并对复制任务限流", "修正规则单位后手动触发清理"},
	},
	{
		Name:     "API 接入",
		Symptoms: []string{"调用接口返回 429 限流", "签名校验偶发失败", "分页结果出现重复记录", "Webhook 回调丢失"},
		Causes:   []string{"租户 QPS 配额低于实际流量", "签名串里的时间戳未统一时区", "分页按非唯一字段排序", "回调地址超时后没有重试队列"},
		Actions:  []string{"提升配额并增加客户端退避", "统一使用 UTC 时间戳重新签名", "改为按唯一键排序并加游标", "开启回调重试并补发失败事件"},
	},
	{
		Name:     "部署与运维",
		Symptoms: []string{"滚动发布卡在等待就绪", "配置中心推送后实例重启", "灰度流量比例不生效", "证书轮换后握手失败"},
		Causes:   []string{"就绪探针超时时间短于冷启动", "配置项类型从字符串变成数组", "网关规则没有下发到边缘节点", "新旧证书链缺少中间 CA"},
		Actions:  []string{"延长探针超时并预热依赖", "回滚配置并增加类型校验", "强制下发规则并清理边缘缓存", "补齐中间证书后重新加载"},
	},
	{
		Name:     "性能优化",
		Symptoms: []string{"列表接口 P99 延迟升高", "数据库连接池频繁耗尽", "缓存命中率突然下降", "消息队列出现大量积压"},
		Causes:   []string{"慢查询缺少复合索引", "连接泄漏导致池被占满", "缓存键加入了随机后缀", "消费者扩容速度跟不上生产"},
		Actions:  []string{"补复合索引并重写分页查询", "修复泄漏点并调小最大连接数", "统一缓存键并预热热点数据", "扩容消费者并限制生产速率"},
	},
	{
		Name:     "安全合规",
		Symptoms: []string{"审计日志缺少关键操作", "敏感字段在导出文件中明文出现", "异常登录未触发风控", "临时访问凭证超过有效期"},
		Causes:   []string{"新接口绕过了统一审计中间件", "导出任务未走脱敏管道", "风控规则只覆盖密码登录", "凭证签发时使用了固定过期时间"},
		Actions:  []string{"接入审计中间件并补录操作", "接入脱敏管道并回收旧文件", "把 SSO 与扫码登录纳入规则", "改为按角色下发最短有效期"},
	},
	{
		Name:     "计费与套餐",
		Symptoms: []string{"账单金额与用量明细对不上", "套餐降级后仍按原价扣费", "免费额度在月初没有重置", "试用期结束后没有转正式订阅"},
		Causes:   []string{"用量聚合任务重复消费事件", "降级生效时间被设置为下个账期", "额度重置任务受时区影响漏跑", "试用到期事件没有订阅方"},
		Actions:  []string{"按事件 ID 去重并重算账单", "立即生效降级并补退差价", "按租户时区补跑重置任务", "补发到期事件并触发转正"},
	},
	{
		Name:     "移动端",
		Symptoms: []string{"iOS 冷启动偶发崩溃", "安卓推送在后台收不到", "离线草稿同步后内容丢失", "深色模式切换后页面闪烁"},
		Causes:   []string{"启动阶段读取了未初始化的数据库", "厂商通道未配置角标权限", "同步冲突解决策略覆盖了本地版本", "主题切换触发了整页重建"},
		Actions:  []string{"延迟初始化并补崩溃符号表", "补齐厂商通道证书与权限", "改为按版本合并并保留草稿", "局部刷新主题减少重建"},
	},
	{
		Name:     "搜索与推荐",
		Symptoms: []string{"搜索关键词无结果", "推荐列表重复曝光同一内容", "热搜榜出现异常词条", "同义词召回效果差"},
		Causes:   []string{"分词器未加载行业词典", "曝光去重窗口配置过短", "刷量请求绕过了风控", "同义词表没有热更新"},
		Actions:  []string{"加载词典并重建索引", "扩大去重窗口并加实时过滤", "接入风控并清理异常词条", "热更新同义词表并重排"},
	},
	{
		Name:     "故障排查",
		Symptoms: []string{"监控出现大量 5xx 告警", "主从延迟持续扩大", "容器频繁 OOMKilled", "跨可用区调用超时"},
		Causes:   []string{"下游依赖线程池被慢请求占满", "大事务阻塞了日志回放", "内存限制低于实际峰值", "可用区间网络抖动"},
		Actions:  []string{"隔离慢请求并扩容线程池", "拆分大事务并提升复制并行度", "调整内存限制并排查泄漏", "切换可用区并观察重试"},
	},
}

var corpusProducts = []string{
	"云盘", "在线文档", "表格", "企业邮箱", "日历", "视频会议",
	"工单系统", "监控平台", "API 网关", "数据库", "消息队列", "对象存储",
}

var corpusRegions = []string{"华东1", "华北2", "华南1", "新加坡", "法兰克福", "弗吉尼亚"}
var corpusVersions = []string{"v3.2.1", "v4.0.0", "v4.1.3", "v5.0.0-rc1", "v5.1.2"}
var corpusTeams = []string{"平台值班组", "存储值班组", "网络值班组", "应用值班组"}
var corpusMetrics = []string{"P99 延迟", "错误率", "队列积压", "CPU 使用率", "连接数", "磁盘 IOPS"}
var corpusSeverities = []string{"P1", "P2", "P3"}
var corpusDurations = []string{"5 分钟", "10 分钟", "30 分钟"}

// GenerateCorpus creates a deterministic synthetic Chinese support corpus and
// a set of labelled queries. The corpus is synthetic on purpose: it is
// license-free, reproducible, and contains unique error codes and ticket IDs so
// that exact kNN has an unambiguous answer.
func GenerateCorpus(seed int64, n, nQueries int) ([]Document, []EvalQuery, error) {
	return GenerateCorpusProfile(seed, n, nQueries, false)
}

// GenerateCorpusProfile is GenerateCorpus with an optional long-form profile.
// The v0.3 chunking benchmark needs documents longer than 1024 runes, so long
// mode appends structured incident sections to every document.
func GenerateCorpusProfile(seed int64, n, nQueries int, long bool) ([]Document, []EvalQuery, error) {
	if n <= 0 {
		return nil, nil, fmt.Errorf("corpus size must be positive")
	}
	if nQueries < 0 {
		return nil, nil, fmt.Errorf("query count must be >= 0")
	}
	rng := rand.New(rand.NewSource(seed))
	docs := make([]Document, 0, n)
	for i := 0; i < n; i++ {
		cat := corpusCategories[rng.Intn(len(corpusCategories))]
		product := corpusProducts[rng.Intn(len(corpusProducts))]
		region := corpusRegions[rng.Intn(len(corpusRegions))]
		version := corpusVersions[rng.Intn(len(corpusVersions))]
		team := corpusTeams[rng.Intn(len(corpusTeams))]
		metric := corpusMetrics[rng.Intn(len(corpusMetrics))]
		severity := corpusSeverities[rng.Intn(len(corpusSeverities))]
		duration := corpusDurations[rng.Intn(len(corpusDurations))]
		symptom := cat.Symptoms[rng.Intn(len(cat.Symptoms))]
		cause := cat.Causes[rng.Intn(len(cat.Causes))]
		action := cat.Actions[rng.Intn(len(cat.Actions))]

		code := fmt.Sprintf("%s-E%04d", codePrefix(cat.Name), 1000+rng.Intn(9000))
		ticket := fmt.Sprintf("T-%06d", 100000+rng.Intn(900000))
		logID := fmt.Sprintf("log-%08x", rng.Uint32())
		year := 2022 + rng.Intn(5)
		id := fmt.Sprintf("kb-%06d", i+1)

		title := fmt.Sprintf("%s：%s（%s）", product, symptom, code)
		content := renderDoc(rng.Intn(4), map[string]string{
			"product": product, "region": region, "version": version,
			"team": team, "metric": metric, "severity": severity,
			"duration": duration, "symptom": symptom, "cause": cause,
			"action": action, "code": code, "ticket": ticket,
			"log": logID, "category": cat.Name,
		})
		if long {
			content = renderLongDoc(content, map[string]string{
				"product": product, "region": region, "version": version,
				"team": team, "metric": metric, "severity": severity,
				"duration": duration, "symptom": symptom, "cause": cause,
				"action": action, "code": code, "ticket": ticket,
				"log": logID, "category": cat.Name,
			})
		}
		docs = append(docs, Document{
			ID:      id,
			Title:   title,
			Content: content,
			Metadata: map[string]any{
				"category": cat.Name,
				"product":  product,
				"version":  version,
				"region":   region,
				"year":     year,
				"severity": severity,
				"code":     code,
				"ticket":   ticket,
				"lang":     "zh",
				"source":   "synthetic",
			},
		})
	}

	queries := make([]EvalQuery, 0, nQueries)
	for i := 0; i < nQueries; i++ {
		doc := docs[rng.Intn(len(docs))]
		meta := doc.Metadata
		code, _ := meta["code"].(string)
		ticket, _ := meta["ticket"].(string)
		product, _ := meta["product"].(string)
		region, _ := meta["region"].(string)
		category, _ := meta["category"].(string)
		symptom := strings.TrimPrefix(doc.Title, product+"：")
		if idx := strings.LastIndex(symptom, "（"); idx > 0 {
			symptom = symptom[:idx]
		}
		var text string
		switch rng.Intn(5) {
		case 0:
			text = fmt.Sprintf("%s %s，错误码 %s 应该怎么处理？", product, symptom, code)
		case 1:
			text = fmt.Sprintf("工单 %s 里的%s问题如何排查？", ticket, category)
		case 2:
			text = fmt.Sprintf("%s 在%s出现%s，可能是什么原因？错误码 %s", product, region, symptom, code)
		case 3:
			text = fmt.Sprintf("%s（%s）的解决步骤是什么？", symptom, code)
		default:
			text = fmt.Sprintf("如何恢复 %s 的监控指标异常？工单 %s，错误码 %s", product, ticket, code)
		}
		q := EvalQuery{
			ID:          fmt.Sprintf("q-%04d", i+1),
			Text:        text,
			RelevantIDs: []string{doc.ID},
		}
		// A third of the queries exercise metadata filtering. The filter is
		// recorded so exact ground truth and ANN search use the same subset.
		switch rng.Intn(3) {
		case 0:
			q.Filter = map[string]string{"category": category}
		case 1:
			q.Filter = map[string]string{"product": product}
		}
		queries = append(queries, q)
	}
	return docs, queries, nil
}

func codePrefix(category string) string {
	switch category {
	case "账号与登录":
		return "AUTH"
	case "支付与退款":
		return "PAY"
	case "订单与物流":
		return "ORD"
	case "数据备份":
		return "BAK"
	case "API 接入":
		return "API"
	case "部署与运维":
		return "OPS"
	case "性能优化":
		return "PERF"
	case "安全合规":
		return "SEC"
	case "计费与套餐":
		return "BILL"
	case "移动端":
		return "APP"
	case "搜索与推荐":
		return "SEARCH"
	default:
		return "INC"
	}
}

func renderDoc(template int, v map[string]string) string {
	switch template {
	case 0:
		return fmt.Sprintf("%s 在%s %s 环境出现%s，错误码 %s。工单 %s 记录：%s。处理步骤：%s；若 %s 未恢复，升级至%s并附日志 %s。",
			v["product"], v["region"], v["version"], v["symptom"], v["code"], v["ticket"],
			v["cause"], v["action"], v["metric"], v["team"], v["log"])
	case 1:
		return fmt.Sprintf("用户反馈 %s %s（%s）。排查发现%s，影响%s部分租户。已执行%s，并观察 %s %s；工单 %s，日志 %s。",
			v["product"], v["symptom"], v["code"], v["cause"], v["region"], v["action"],
			v["metric"], v["duration"], v["ticket"], v["log"])
	case 2:
		return fmt.Sprintf("%s告警：%s %s 在%s触发%s，错误码 %s。根因：%s。处置：%s。复盘结论写入 %s，采样日志 %s。",
			v["category"], v["product"], v["version"], v["region"], v["symptom"], v["code"],
			v["cause"], v["action"], v["ticket"], v["log"])
	default:
		return fmt.Sprintf("工单 %s｜%s｜%s｜%s。%s 表示%s。建议先%s，再用 %s 验证；仍异常联系%s，日志 %s。",
			v["ticket"], v["product"], v["severity"], v["symptom"], v["code"], v["cause"],
			v["action"], v["metric"], v["team"], v["log"])
	}
}

// renderLongDoc appends structured incident sections so chunk sizes of
// 256/512/1024 runes produce different numbers of chunks.
func renderLongDoc(base string, v map[string]string) string {
	sections := []string{
		fmt.Sprintf("影响范围：%s 产品 %s 版本，主要影响%s区域的共享集群与专属集群。监控显示 %s 在告警窗口内持续异常，部分租户的请求成功率下降，重试流量抬高了入口网关的连接数。",
			v["product"], v["version"], v["region"], v["metric"]),
		fmt.Sprintf("时间线：T0 收到 %s 告警；T+3 分钟确认 %s；T+8 分钟完成初步止损；T+%s 指标恢复到基线。值班记录、工单 %s 与日志 %s 已关联到同一事件。",
			v["severity"], v["symptom"], v["duration"], v["ticket"], v["log"]),
		fmt.Sprintf("排查过程：先检查入口流量、依赖健康度和最近变更，再对比同产品其他地域。通过采样日志 %s 定位到 %s 相关调用链，排除了网络抖动、容量不足和上游限流三类常见误判。",
			v["log"], v["code"]),
		fmt.Sprintf("根因分析：%s。该问题在特定并发与重试组合下更容易出现，单次请求很难复现；历史工单中同类错误码 %s 也指向相同模块。", v["cause"], v["code"]),
		fmt.Sprintf("处置步骤：第一步，%s；第二步，保留现场日志与关键指标快照；第三步，按产品灰度节奏恢复流量，并观察 %s 是否稳定。若 10 分钟内仍异常，升级至%s。",
			v["action"], v["metric"], v["team"]),
		fmt.Sprintf("验证方式：用只读流量回放验证核心链路，检查 %s 的 P50/P95、错误率和队列积压；同时核对业务侧的订单、支付或回调补偿是否追平，确认没有静默丢失。", v["metric"]),
		fmt.Sprintf("回滚与兜底：如果灰度阶段指标再次恶化，立即回滚到上一个稳定版本 %s，并关闭新特性开关；对已经失败的事件通过补偿任务重放，避免用户侧重复操作。", v["version"]),
		fmt.Sprintf("预防措施：为该场景补充告警阈值、压测用例和变更检查项；把错误码 %s 加入排障手册，并在发布前验证监控面板、日志采集与回滚脚本都可用。", v["code"]),
		fmt.Sprintf("容量评估：按当前峰值流量与重试系数估算，%s 集群还需要预留 30%% 的突发容量；若短期内无法扩容，应先限制非核心租户的并发，并准备降级开关。", v["region"]),
		fmt.Sprintf("沟通记录：值班同学在 %s 内同步了影响范围、临时方案和下一次更新时间；对受影响租户发出公告，并约定复盘会议，跟踪 %s 的修复与验证结果。", v["duration"], v["ticket"]),
		fmt.Sprintf("关联信息：工单 %s，日志 %s，类别 %s，严重级别 %s，负责团队 %s。复盘结论应在本周内同步到知识库，并关联到后续的容量规划与稳定性专项。",
			v["ticket"], v["log"], v["category"], v["severity"], v["team"]),
	}
	return base + "\n\n" + strings.Join(sections, "\n\n")
}
