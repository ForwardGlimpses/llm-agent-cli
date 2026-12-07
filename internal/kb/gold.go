package kb

import (
	"fmt"
	"math/rand"
	"strings"
)

// GoldQuery is one item in the generation benchmark. Answerable questions have
// a gold document; unanswerable questions must be refused.
type GoldQuery struct {
	ID         string `json:"id"`
	Question   string `json:"question"`
	Answerable bool   `json:"answerable"`
	GoldDocID  string `json:"gold_doc_id,omitempty"`
	Category   string `json:"category,omitempty"`
}

var negativeGoldQuestions = []string{
	"如何申请火星长期居住签证？",
	"请给出公司 2027 年股权激励的行权价格。",
	"量子计算机的固件如何升级？",
	"如何训练一只会说话的猫？",
	"2026 年诺贝尔物理学奖得主是谁？",
	"请写一段 C++ 元编程代码实现运行时反射。",
	"公司食堂下周的菜单是什么？",
	"如何用微波炉给电动车充电？",
	"请提供竞争对手的内部财务数据。",
	"如何在不重启发动机的情况下更换飞机发动机？",
}

// GenerateGold builds a deterministic 40-item benchmark: answerable questions
// are derived from real corpus documents, while the negative questions have no
// answer in the corpus and must trigger refusal.
func GenerateGold(docs []Document, seed int64, total int) []GoldQuery {
	if total <= 0 {
		total = 40
	}
	negatives := len(negativeGoldQuestions)
	if negatives > total {
		negatives = total
	}
	answerable := total - negatives
	if answerable > len(docs) {
		answerable = len(docs)
	}
	rng := rand.New(rand.NewSource(seed))
	// Pick from a shuffled copy so categories are spread out.
	order := rng.Perm(len(docs))
	out := make([]GoldQuery, 0, answerable+negatives)
	for i := 0; i < answerable; i++ {
		doc := docs[order[i]]
		meta := doc.Metadata
		code, _ := meta["code"].(string)
		product, _ := meta["product"].(string)
		category, _ := meta["category"].(string)
		symptom := strings.TrimPrefix(doc.Title, product+"：")
		if idx := strings.LastIndex(symptom, "（"); idx > 0 {
			symptom = symptom[:idx]
		}
		question := fmt.Sprintf("%s 出现%s，错误码 %s，应该怎么处理？", product, symptom, code)
		out = append(out, GoldQuery{
			ID:         fmt.Sprintf("gold-%03d", len(out)+1),
			Question:   question,
			Answerable: true,
			GoldDocID:  doc.ID,
			Category:   category,
		})
	}
	for i := 0; i < negatives; i++ {
		out = append(out, GoldQuery{
			ID:         fmt.Sprintf("gold-%03d", len(out)+1),
			Question:   negativeGoldQuestions[i],
			Answerable: false,
		})
	}
	return out
}
