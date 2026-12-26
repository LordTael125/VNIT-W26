package main

import (
	"reflect"
	"testing"
)

func TestConcurrentFailedLoginAggregation(t *testing.T) {
	events := []Event{
		{ID: 1, Type: "LOGIN_FAILED", IP: "10.0.0.1"},
		{ID: 2, Type: "LOGIN_FAILED", IP: "10.0.0.1"},
		{ID: 3, Type: "LOGIN_FAILED", IP: "10.0.0.1"},
		{ID: 4, Type: "LOGIN_FAILED", IP: "10.0.0.1"},
		{ID: 5, Type: "LOGIN_FAILED", IP: "10.0.0.1"},
		{ID: 6, Type: "LOGIN_FAILED", IP: "10.0.0.2"},
		{ID: 7, Type: "LOGIN_FAILED", IP: "10.0.0.2"},
		{ID: 8, Type: "FILE_ACCESS", Resource: "a.txt"},
		{ID: 9, Type: "FILE_ACCESS", Resource: "b.txt"},
		{ID: 10, Type: "LOGIN"},
	}

	seq := runSequential(events, 11, 1, false, false)
	conc := runConcurrent(events, 11, 1, 2, false, false)

	if !reflect.DeepEqual(seq.FailedLogin, conc.FailedLogin) {
		t.Fatalf("failed login mismatch: seq=%v conc=%v", seq.FailedLogin, conc.FailedLogin)
	}
	if !reflect.DeepEqual(flaggedIPs(conc.FailedLogin), []string{"10.0.0.1"}) {
		t.Fatalf("expected [10.0.0.1] flagged, got %v", flaggedIPs(conc.FailedLogin))
	}
	top, cnt := topResources(conc.FileAccess)
	if cnt != 1 || !reflect.DeepEqual(top, []string{"a.txt", "b.txt"}) {
		t.Fatalf("expected tied resources [a.txt b.txt] with count 1, got %v (%d)", top, cnt)
	}
}

func TestPriorityDispatchThreeHighThenOneNormal(t *testing.T) {
	q := newPrioQueue()
	q.push(Event{ID: 1, Type: "LOGIN"})
	q.push(Event{ID: 2, Type: "LOGIN_FAILED"})
	q.push(Event{ID: 3, Type: "LOGIN_FAILED"})
	q.push(Event{ID: 4, Type: "LOGIN_FAILED"})
	q.push(Event{ID: 5, Type: "LOGIN_FAILED"})
	q.push(Event{ID: 6, Type: "FILE_ACCESS"})
	q.close()

	var got []int
	for {
		ev, ok := q.pop()
		if !ok {
			break
		}
		got = append(got, ev.ID)
	}
	want := []int{2, 3, 4, 1, 5, 6}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("expected dispatch order %v, got %v", want, got)
	}
}

func TestAccountingAndHighPriorityRetryUnderFaults(t *testing.T) {
	events, total, malformed, err := parseFile("../data/small.log")
	if err != nil {
		t.Fatalf("parseFile failed: %v", err)
	}

	res := runConcurrent(events, total, malformed, 2, false, true)
	missing := missingIDs(events, res.Terminal)

	if res.Duplicates != 0 {
		t.Errorf("expected 0 duplicate terminal IDs, got %d", res.Duplicates)
	}
	if missing != 0 {
		t.Errorf("expected 0 missing IDs, got %d", missing)
	}
	if res.Total != res.Malformed+res.Successful+res.Failed {
		t.Errorf("accounting mismatch: total=%d sum=%d", res.Total, res.Malformed+res.Successful+res.Failed)
	}
	if res.RetryAttempts == 0 || res.Failed == 0 {
		t.Errorf("expected high-priority retries (%d) and normal permanent failures (%d)", res.RetryAttempts, res.Failed)
	}
}
