package kb

import (
	"encoding/json"
	"testing"
	"time"
)

func TestPercentile(t *testing.T) {
	d := []time.Duration{5 * time.Millisecond, 1 * time.Millisecond, 3 * time.Millisecond, 2 * time.Millisecond, 4 * time.Millisecond}
	if got := percentile(d, 50); got != 3*time.Millisecond {
		t.Fatalf("p50 = %v", got)
	}
	if got := percentile(d, 95); got != 5*time.Millisecond {
		t.Fatalf("p95 = %v", got)
	}
	if got := percentile(nil, 50); got != 0 {
		t.Fatalf("empty p50 = %v", got)
	}
}

func TestMergeFilter(t *testing.T) {
	global := map[string]string{"lang": "zh", "year": "2025"}
	query := map[string]string{"year": "2024", "category": "API 接入"}
	got := mergeFilter(global, query)
	if got["lang"] != "zh" || got["year"] != "2024" || got["category"] != "API 接入" {
		t.Fatalf("merged = %v", got)
	}
	if len(mergeFilter(nil, nil)) != 0 {
		t.Fatal("nil filters should stay nil")
	}
}

func TestFilterJSONParsesScalars(t *testing.T) {
	b, err := filterJSON(map[string]string{"year": "2024", "lang": "zh", "draft": "true"})
	if err != nil {
		t.Fatal(err)
	}
	var obj map[string]any
	if err := json.Unmarshal(b, &obj); err != nil {
		t.Fatal(err)
	}
	if obj["year"] != float64(2024) {
		t.Fatalf("year = %#v, want number", obj["year"])
	}
	if obj["lang"] != "zh" || obj["draft"] != true {
		t.Fatalf("unexpected filter: %#v", obj)
	}
	if _, err := filterJSON(map[string]string{"": "x"}); err == nil {
		t.Fatal("empty key should fail")
	}
}

func TestIndexSpecValidate(t *testing.T) {
	valid := []IndexSpec{
		{Type: IndexHNSW, M: 16, EfConstruction: 64},
		{Type: IndexIVFFlat, Lists: 128},
		{Type: IndexNone},
		{Type: IndexExact},
	}
	for _, spec := range valid {
		if err := spec.Validate(); err != nil {
			t.Errorf("%+v: %v", spec, err)
		}
	}
	invalid := []IndexSpec{
		{Type: IndexHNSW, M: 1, EfConstruction: 64},
		{Type: IndexHNSW, M: 16, EfConstruction: 2},
		{Type: IndexIVFFlat, Lists: 0},
		{Type: "btree"},
	}
	for _, spec := range invalid {
		if err := spec.Validate(); err == nil {
			t.Errorf("%+v should be invalid", spec)
		}
	}
}
