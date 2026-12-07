package rag

import (
	"context"
	"fmt"

	"agentcli/internal/kb"
)

// GoldMetrics summarizes the generation benchmark.
type GoldMetrics struct {
	Total              int     `json:"total"`
	Answerable         int     `json:"answerable"`
	Negative           int     `json:"negative"`
	CitationValidity   float64 `json:"citation_validity"`
	Coverage           float64 `json:"coverage"`
	GoldHit            float64 `json:"gold_hit"`
	NegativeRefusal    float64 `json:"negative_refusal"`
	RefusedNegatives   int     `json:"refused_negatives"`
	AnswerableRefusals int     `json:"answerable_refusals"`
}

// EvaluateGold runs the answerer over a gold set and computes the four
// acceptance metrics: citation validity, citation coverage, gold-document hit,
// and negative refusal.
func EvaluateGold(ctx context.Context, answerer *Answerer, gold []kb.GoldQuery, progress func(string)) (GoldMetrics, []*Answer, error) {
	m := GoldMetrics{Total: len(gold)}
	answers := make([]*Answer, 0, len(gold))
	var coverageSum float64
	for i, q := range gold {
		if err := ctx.Err(); err != nil {
			return m, answers, err
		}
		ans, err := answerer.Answer(ctx, q.Question)
		if err != nil {
			return m, answers, fmt.Errorf("gold %s: %w", q.ID, err)
		}
		answers = append(answers, ans)
		if q.Answerable {
			m.Answerable++
			if ans.Refused {
				m.AnswerableRefusals++
			}
			coverageSum += ans.Coverage
			if ans.CitationValid && len(ans.Citations) > 0 && citedDoc(ans, q.GoldDocID) {
				m.GoldHit++
			}
			if ans.CitationValid && len(ans.Citations) > 0 && !ans.Refused {
				m.CitationValidity++
			}
		} else {
			m.Negative++
			if ans.Refused {
				m.RefusedNegatives++
			}
		}
		if progress != nil && (i+1)%10 == 0 {
			progress(fmt.Sprintf("answered %d/%d", i+1, len(gold)))
		}
	}
	if m.Answerable > 0 {
		m.CitationValidity /= float64(m.Answerable)
		m.Coverage = coverageSum / float64(m.Answerable)
		m.GoldHit /= float64(m.Answerable)
	}
	if m.Negative > 0 {
		m.NegativeRefusal = float64(m.RefusedNegatives) / float64(m.Negative)
	}
	return m, answers, nil
}

func citedDoc(ans *Answer, docID string) bool {
	if docID == "" {
		return false
	}
	for _, idx := range ans.Citations {
		if idx >= 1 && idx <= len(ans.Contexts) && ans.Contexts[idx-1].DocID == docID {
			return true
		}
	}
	return false
}
