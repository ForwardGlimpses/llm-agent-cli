package rag

import (
	"context"
	"fmt"
	"math"
	"sort"
	"strings"
	"unicode"
)

// ExtractiveGenerator is a deterministic offline answerer used for CI and for
// benchmark runs without an LLM key. It selects the sentences with the highest
// character-bigram overlap and cites their context numbers. It is not a
// replacement for an LLM, but it exercises the same citation/coverage/refusal
// contract.
type ExtractiveGenerator struct{}

// Generate implements Generator.
func (g *ExtractiveGenerator) Generate(ctx context.Context, req GenerateRequest) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	return ExtractAnswer(req.Question, req.Contexts), nil
}

type sentenceCandidate struct {
	context int
	text    string
	score   float64
}

// ExtractAnswer builds a cited extractive answer. It returns RefusalText if no
// sentence shares a meaningful term with the question.
func ExtractAnswer(question string, contexts []Context) string {
	qgrams := strongGrams(question)
	if len(qgrams) == 0 {
		return RefusalText
	}
	hasQuestionID := false
	for g := range qgrams {
		if isIdentifier(g) {
			hasQuestionID = true
			break
		}
	}
	var candidates []sentenceCandidate
	for _, c := range contexts {
		for _, s := range splitSentences(c.Content) {
			sgrams := strongGrams(s)
			overlap := 0
			hasIdentifier := false
			for g := range sgrams {
				if !qgrams[g] {
					continue
				}
				overlap++
				if isIdentifier(g) {
					hasIdentifier = true
				}
			}
			if overlap == 0 {
				continue
			}
			if hasQuestionID && !hasIdentifier {
				continue
			}
			if !hasQuestionID && overlap < 4 {
				continue
			}
			// Prefer earlier contexts, then sentences with more query overlap.
			score := float64(overlap)/math.Sqrt(float64(len(sgrams)+1)) + 0.02*float64(len(contexts)-c.Index)
			candidates = append(candidates, sentenceCandidate{context: c.Index, text: s, score: score})
		}
	}
	if len(candidates) == 0 {
		return RefusalText
	}
	sort.SliceStable(candidates, func(i, j int) bool { return candidates[i].score > candidates[j].score })
	seen := map[int]bool{}
	var selected []sentenceCandidate
	for _, c := range candidates {
		if seen[c.context] {
			continue
		}
		seen[c.context] = true
		selected = append(selected, c)
		if len(selected) >= 3 {
			break
		}
	}
	var b strings.Builder
	for _, c := range selected {
		fmt.Fprintf(&b, "%s [%d]\n", strings.TrimSpace(c.text), c.context)
	}
	return strings.TrimSpace(b.String())
}

// grams lowercases text and returns character bigrams plus ASCII word tokens.
func grams(text string) map[string]bool {
	out := map[string]bool{}
	runes := []rune(strings.ToLower(text))
	var ascii strings.Builder
	flush := func() {
		if ascii.Len() >= 2 {
			out[ascii.String()] = true
		}
		ascii.Reset()
	}
	for i, r := range runes {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			if r < 128 {
				ascii.WriteRune(r)
			} else {
				flush()
				if i+1 < len(runes) && unicode.Is(unicode.Han, runes[i+1]) {
					out[string(runes[i:i+2])] = true
				}
			}
		} else {
			flush()
		}
	}
	flush()
	return out
}

var stopBigrams = map[string]bool{
	"如何": true, "什么": true, "怎么": true, "怎样": true, "可以": true, "需要": true,
	"使用": true, "问题": true, "处理": true, "公司": true, "系统": true, "数据": true,
	"价格": true, "内部": true, "提供": true, "一下": true, "哪些": true, "是否": true,
	"以及": true, "这个": true, "那个": true, "进行": true, "通过": true, "相关": true,
	"没有": true, "已经": true, "因为": true, "所以": true, "如果": true, "但是": true,
	"我们": true, "你们": true, "他们": true, "请问": true, "帮我": true, "为什": true,
	"应该": true, "可能": true, "出现": true, "错误": true, "解决": true, "步骤": true,
	"排查": true, "申请": true, "实现": true, "充电": true, "竞争": true, "对手": true,
}

// strongGrams removes generic Chinese bigrams and short/year-like ASCII tokens.
func strongGrams(text string) map[string]bool {
	out := grams(text)
	for g := range out {
		if stopBigrams[g] || isYear(g) {
			delete(out, g)
			continue
		}
		if isASCII(g) && len(g) < 3 {
			delete(out, g)
		}
	}
	return out
}

func isASCII(s string) bool {
	for _, r := range s {
		if r >= 128 {
			return false
		}
	}
	return true
}

func isYear(s string) bool {
	if len(s) != 4 || !isASCII(s) {
		return false
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return (s[0] == '1' && s[1] == '9') || (s[0] == '2' && s[1] == '0')
}

func isIdentifier(s string) bool {
	if !isASCII(s) || len(s) < 4 || isYear(s) {
		return false
	}
	hasDigit := false
	for _, r := range s {
		if r >= '0' && r <= '9' {
			hasDigit = true
		}
	}
	return hasDigit
}
