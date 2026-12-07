package kb

import (
	"math"
	"testing"
)

func TestNormalizeMakesUnitVector(t *testing.T) {
	v := Normalize([]float32{3, 4})
	if math.Abs(float64(v[0])-0.6) > 1e-6 || math.Abs(float64(v[1])-0.8) > 1e-6 {
		t.Fatalf("Normalize([3 4]) = %v, want [0.6 0.8]", v)
	}
	if err := CheckUnit(v, 1e-6); err != nil {
		t.Fatal(err)
	}
	// Normalize must not mutate its input.
	raw := []float32{2, 0}
	_ = Normalize(raw)
	if raw[0] != 2 {
		t.Fatalf("Normalize mutated input: %v", raw)
	}
}

func TestNormalizeZeroVector(t *testing.T) {
	v := Normalize([]float32{0, 0, 0})
	if Norm(v) != 0 {
		t.Fatalf("zero vector norm = %v", Norm(v))
	}
	if err := CheckUnit(v, 1e-6); err == nil {
		t.Fatal("zero vector should not pass CheckUnit")
	}
}

func TestCosineAndL2AgreeOnUnitVectors(t *testing.T) {
	a := Normalize([]float32{1, 2, 3, 4})
	b := Normalize([]float32{4, 3, 2, 1})
	cos, err := Cosine(a, b)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := L2(a, b)
	if err != nil {
		t.Fatal(err)
	}
	// For unit vectors: ||a-b||^2 = 2 - 2*cos(a,b).
	want := math.Sqrt(2 - 2*cos)
	if math.Abs(l2-want) > 1e-6 {
		t.Fatalf("l2=%.8f, sqrt(2-2cos)=%.8f", l2, want)
	}
}

func TestCosineRejectsLengthMismatch(t *testing.T) {
	if _, err := Cosine([]float32{1}, []float32{1, 2}); err == nil {
		t.Fatal("mismatched lengths should fail")
	}
}
