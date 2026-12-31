package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"
)

func TestClassifyWithSystemOne(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/systemone" {
			t.Errorf("unexpected path: %s", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		var req systemOneRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		if req.Questions["category"].Type != "choice" {
			t.Errorf("question type = %q, want choice", req.Questions["category"].Type)
		}
		if len(req.Questions["category"].Criteria) != 2 {
			t.Errorf("criteria len = %d, want 2", len(req.Questions["category"].Criteria))
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"model": "qwen-decision",
			"answers": {
				"category": {
					"type": "choice",
					"choice": "Work > Coding",
					"probabilities": {
						"Work > Coding": 0.88,
						"Media > Video": 0.12
					},
					"confidence": 0.88
				}
			}
		}`))
	}))
	defer srv.Close()

	item := ItemSummary{
		Key:          "github.com",
		Source:       "web",
		SampleTitles: []string{"Pull Request #42"},
	}
	cats := [][]string{{"Work", "Coding"}, {"Media", "Video"}}
	res, err := ClassifyWithSystemOne(context.Background(), srv.Client(), srv.URL, "qwen-decision", item, cats)
	if err != nil {
		t.Fatalf("ClassifyWithSystemOne error: %v", err)
	}
	if !reflect.DeepEqual(res.Category, []string{"Work", "Coding"}) {
		t.Fatalf("Category = %v, want [Work Coding]", res.Category)
	}
	if res.Confidence != 0.88 {
		t.Fatalf("Confidence = %v, want 0.88", res.Confidence)
	}
	if res.Margin < 0.75 || res.Margin > 0.77 {
		t.Fatalf("Margin = %v, want ~0.76", res.Margin)
	}
	if !ShouldAcceptDecision(res, 0.80, 0.20) {
		t.Fatal("expected ShouldAcceptDecision true")
	}
	if ShouldAcceptDecision(res, 0.90, 0.20) {
		t.Fatal("expected ShouldAcceptDecision false for minConf=0.90")
	}
}

func TestFilterClosedSetItems(t *testing.T) {
	cats := [][]string{{"Work", "Coding"}, {"Media", "Video"}}
	items := []EvalItem{
		{ID: "1", ExpectedAction: "assign", ExpectedCategory: []string{"Work", "Coding"}},
		{ID: "2", ExpectedAction: "new_category", ExpectedCategory: []string{"Finance", "Crypto"}},
		{ID: "3", ExpectedAction: "assign", ExpectedCategory: []string{"Unknown", "Thing"}},
		{ID: "4", ExpectedAction: "reclassify", ExpectedCategory: []string{"Media", "Video"}},
	}
	got := FilterClosedSetItems(items, cats)
	if len(got) != 2 || got[0].ID != "1" || got[1].ID != "4" {
		t.Fatalf("FilterClosedSetItems = %+v, want IDs 1 and 4", got)
	}
}

func TestComputeDecisionThresholdSweep(t *testing.T) {
	decisions := []DecisionResult{
		{Confidence: 0.92, Margin: 0.80},
		{Confidence: 0.70, Margin: 0.25},
		{Confidence: 0.40, Margin: 0.05},
	}
	results := []EvalResult{
		{ExactMatch: true, Acceptable: true, TopLevelMatch: true},
		{ExactMatch: false, Acceptable: true, TopLevelMatch: true},
		{ExactMatch: false, Acceptable: false, TopLevelMatch: false},
	}
	rows := ComputeDecisionThresholdSweep(decisions, results)
	if len(rows) == 0 {
		t.Fatal("expected non-empty sweep rows")
	}
	var found bool
	for _, r := range rows {
		if r.MinConf == 0.85 && r.MinMargin == 0.20 {
			found = true
			if r.Accepted != 1 || r.Escalated != 2 || r.AcceptPrec != 1.0 {
				t.Fatalf("unexpected row: %+v", r)
			}
		}
	}
	if !found {
		t.Fatal("expected row for MinConf=0.85, MinMargin=0.20")
	}
}

func TestPartitionByDecision(t *testing.T) {
	items := []EvalItem{
		{ID: "1", Mode: "uncategorized", ExpectedAction: "assign", Item: ItemSummary{Key: "github.com", Source: "web"}},
		{ID: "2", Mode: "uncategorized", ExpectedAction: "assign", Item: ItemSummary{Key: "mystery.io", Source: "web"}},
		{ID: "3", Mode: "uncategorized", ExpectedAction: "new_category", Item: ItemSummary{Key: "newapp", Source: "app"}},
		{ID: "4", Mode: "full", ExpectedAction: "keep", Item: ItemSummary{Key: "vscode", Source: "app", Category: []string{"Work", "Coding"}}},
	}
	decisions := []DecisionResult{
		{Key: "github.com", Category: []string{"Work", "Coding"}, Confidence: 0.92, Margin: 0.85},
		{Key: "mystery.io", Category: []string{"Media", "Video"}, Confidence: 0.45, Margin: 0.10},
		{Key: "newapp", Category: []string{"Other"}, Confidence: 0.99, Margin: 0.95},
		{Key: "vscode", Category: []string{"Work", "Coding"}, Confidence: 0.90, Margin: 0.80},
	}
	accepted, escalated := PartitionByDecision(items, decisions, 0.70, 0.70)
	if len(accepted) != 2 {
		t.Fatalf("accepted len = %d, want 2", len(accepted))
	}
	if accepted["github.com"].Action != "assign" || accepted["vscode"].Action != "keep" {
		t.Fatalf("unexpected accepted actions: %+v", accepted)
	}
	if len(escalated) != 2 || escalated[0].ID != "2" || escalated[1].ID != "3" {
		t.Fatalf("escalated = %+v, want IDs 2 and 3", escalated)
	}
}
