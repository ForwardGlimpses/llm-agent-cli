package kb

import "testing"

func TestGenerateGold(t *testing.T) {
	docs, _, err := GenerateCorpus(5, 100, 20)
	if err != nil {
		t.Fatal(err)
	}
	gold := GenerateGold(docs, 5, 40)
	if len(gold) != 40 {
		t.Fatalf("got %d gold items", len(gold))
	}
	answerable, negative := 0, 0
	for _, g := range gold {
		if g.Answerable {
			answerable++
			if g.GoldDocID == "" {
				t.Fatalf("answerable gold %s has no doc", g.ID)
			}
		} else {
			negative++
			if g.GoldDocID != "" {
				t.Fatalf("negative gold %s has a doc", g.ID)
			}
		}
	}
	if answerable != 30 || negative != 10 {
		t.Fatalf("answerable=%d negative=%d", answerable, negative)
	}
	gold2 := GenerateGold(docs, 5, 40)
	for i := range gold {
		if gold[i].Question != gold2[i].Question {
			t.Fatalf("gold is not deterministic at %d", i)
		}
	}
}
