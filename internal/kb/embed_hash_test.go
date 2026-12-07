package kb

import (
	"context"
	"math"
	"testing"
)

func TestHashEmbedderIsDeterministicAndUnit(t *testing.T) {
	h := NewHashEmbedder(128)
	texts := []string{"支付回调乱序导致订单待付款", "支付回调乱序导致订单待付款", "完全不同的内容"}
	vecs, err := h.Embed(context.Background(), texts)
	if err != nil {
		t.Fatal(err)
	}
	if len(vecs) != 3 {
		t.Fatalf("got %d vectors", len(vecs))
	}
	for i, v := range vecs {
		if len(v) != 128 {
			t.Fatalf("vector %d has %d dims", i, len(v))
		}
		if err := CheckUnit(v, 1e-4); err != nil {
			t.Fatalf("vector %d: %v", i, err)
		}
	}
	for j := range vecs[0] {
		if vecs[0][j] != vecs[1][j] {
			t.Fatalf("same text produced different vectors at %d", j)
		}
	}
}

func TestHashEmbedderRelatedTextsRankHigher(t *testing.T) {
	h := NewHashEmbedder(384)
	vecs, err := h.Embed(context.Background(), []string{
		"支付回调乱序导致订单待付款怎么处理",
		"支付成功但订单仍显示待付款，支付回调被网关重试后乱序",
		"单点登录回调后白屏，成员邀请链接过期",
	})
	if err != nil {
		t.Fatal(err)
	}
	near, _ := Cosine(vecs[0], vecs[1])
	far, _ := Cosine(vecs[0], vecs[2])
	if near <= far {
		t.Fatalf("related similarity %.4f should exceed unrelated %.4f", near, far)
	}
	if near < 0.2 {
		t.Fatalf("related similarity too low: %.4f", near)
	}
}

func TestHashEmbedderRejectsEmptyText(t *testing.T) {
	h := NewHashEmbedder(64)
	if _, err := h.Embed(context.Background(), []string{"   ，。！"}); err == nil {
		t.Fatal("punctuation-only text should not produce a vector")
	}
}

func TestHashEmbedderStableAcrossDimensions(t *testing.T) {
	a := NewHashEmbedder(64)
	b := NewHashEmbedder(64)
	va, err := a.Embed(context.Background(), []string{"错误码 PAY-E6010"})
	if err != nil {
		t.Fatal(err)
	}
	vb, err := b.Embed(context.Background(), []string{"错误码 PAY-E6010"})
	if err != nil {
		t.Fatal(err)
	}
	for i := range va[0] {
		if math.Abs(float64(va[0][i]-vb[0][i])) > 1e-9 {
			t.Fatalf("different embedder instances disagree at %d", i)
		}
	}
}
