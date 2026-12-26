package main

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"
	"time"
)

type Event struct {
	ID       int
	Date     string
	Time     string
	Type     string
	User     string
	IP       string
	Resource string
}

type Result struct {
	Total          int
	Malformed      int
	Valid          int
	Successful     int
	SuccessfulHigh int
	Failed         int
	RetryAttempts  int
	FailedLogin    map[string]int
	FileAccess     map[string]int
	LoginCount     int
	Terminal       map[int]string
	Duplicates     int
	DispatchLog    []string
}

func newResult() Result {
	return Result{
		FailedLogin: make(map[string]int),
		FileAccess:  make(map[string]int),
		Terminal:    make(map[int]string),
	}
}

type prioQueue struct {
	mu         sync.Mutex
	cond       *sync.Cond
	high       []Event
	normal     []Event
	consecHigh int
	closed     bool
	log        []string
}

func newPrioQueue() *prioQueue {
	q := &prioQueue{}
	q.cond = sync.NewCond(&q.mu)
	return q
}

func (q *prioQueue) push(ev Event) {
	q.mu.Lock()
	if ev.Type == "LOGIN_FAILED" {
		q.high = append(q.high, ev)
	} else {
		q.normal = append(q.normal, ev)
	}
	q.cond.Signal()
	q.mu.Unlock()
}

func (q *prioQueue) pop() (Event, bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	for len(q.high)+len(q.normal) == 0 && !q.closed {
		q.cond.Wait()
	}
	if len(q.high)+len(q.normal) == 0 && q.closed {
		return Event{}, false
	}

	var ev Event
	if len(q.high) > 0 && (len(q.normal) == 0 || q.consecHigh < 3) {
		ev = q.high[0]
		q.high = q.high[1:]
		q.consecHigh++
		q.log = append(q.log, fmt.Sprintf("ID=%d HIGH", ev.ID))
		return ev, true
	}

	ev = q.normal[0]
	q.normal = q.normal[1:]
	q.consecHigh = 0
	q.log = append(q.log, fmt.Sprintf("ID=%d NORMAL", ev.ID))
	return ev, true
}

func (q *prioQueue) close() {
	q.mu.Lock()
	q.closed = true
	q.cond.Broadcast()
	q.mu.Unlock()
}

func parseFile(path string) ([]Event, int, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, 0, err
	}
	defer f.Close()

	var events []Event
	total, malformed := 0, 0
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		total++
		fields := strings.Fields(line)
		if len(fields) != 6 {
			malformed++
			continue
		}
		etype := fields[2]
		if etype != "LOGIN" && etype != "LOGIN_FAILED" && etype != "FILE_ACCESS" {
			malformed++
			continue
		}
		events = append(events, Event{
			ID:       total,
			Date:     fields[0],
			Time:     fields[1],
			Type:     etype,
			User:     fields[3],
			IP:       fields[4],
			Resource: fields[5],
		})
	}
	return events, total, malformed, scanner.Err()
}

func processEvent(ev Event, slow, fault bool, allowRetry bool) (bool, int) {
	if slow && ev.ID%10 == 0 {
		time.Sleep(5 * time.Millisecond)
	}
	if fault && ev.ID%17 == 0 {
		if allowRetry && ev.Type == "LOGIN_FAILED" {
			if slow && ev.ID%10 == 0 {
				time.Sleep(5 * time.Millisecond)
			}
			return true, 1
		}
		return false, 0
	}
	return true, 0
}

func applyAggregate(res *Result, ev Event) {
	switch ev.Type {
	case "LOGIN_FAILED":
		res.FailedLogin[ev.IP]++
		res.SuccessfulHigh++
	case "FILE_ACCESS":
		res.FileAccess[ev.Resource]++
	case "LOGIN":
		res.LoginCount++
	}
}

func runSequential(events []Event, total, malformed int, slow, fault bool) Result {
	res := newResult()
	res.Total = total
	res.Malformed = malformed
	res.Valid = len(events)

	for _, ev := range events {
		ok, retries := processEvent(ev, slow, fault, false)
		res.RetryAttempts += retries
		if !ok {
			res.Failed++
			res.Terminal[ev.ID] = "FAILED"
			continue
		}
		res.Successful++
		res.Terminal[ev.ID] = "SUCCESS"
		applyAggregate(&res, ev)
	}
	return res
}

func runConcurrent(events []Event, total, malformed, workers int, slow, fault bool) Result {
	if workers > 2 {
		workers = 2
	}
	if workers < 1 {
		workers = 1
	}

	res := newResult()
	res.Total = total
	res.Malformed = malformed
	res.Valid = len(events)

	q := newPrioQueue()
	for _, ev := range events {
		q.push(ev)
	}
	q.close()

	var mu sync.Mutex
	var wg sync.WaitGroup

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				ev, ok := q.pop()
				if !ok {
					return
				}
				succ, retries := processEvent(ev, slow, fault, true)
				mu.Lock()
				res.RetryAttempts += retries
				if _, exists := res.Terminal[ev.ID]; exists {
					res.Duplicates++
				} else if succ {
					res.Terminal[ev.ID] = "SUCCESS"
					res.Successful++
					applyAggregate(&res, ev)
				} else {
					res.Terminal[ev.ID] = "FAILED"
					res.Failed++
				}
				mu.Unlock()
			}
		}()
	}

	wg.Wait()
	res.DispatchLog = q.log
	return res
}

func flaggedIPs(counts map[string]int) []string {
	var flagged []string
	for ip, c := range counts {
		if c >= 5 {
			flagged = append(flagged, ip)
		}
	}
	sort.Strings(flagged)
	return flagged
}

func topResources(counts map[string]int) ([]string, int) {
	maxCount := 0
	var top []string
	for res, c := range counts {
		if c > maxCount {
			maxCount = c
			top = []string{res}
		} else if c == maxCount && c > 0 {
			top = append(top, res)
		}
	}
	sort.Strings(top)
	return top, maxCount
}

func missingIDs(events []Event, terminal map[int]string) int {
	missing := 0
	for _, ev := range events {
		if _, ok := terminal[ev.ID]; !ok {
			missing++
		}
	}
	return missing
}

func main() {
	file := flag.String("file", "data/small.log", "input log file")
	mode := flag.String("mode", "seq", "processing mode: seq or conc")
	workers := flag.Int("workers", 2, "number of workers for conc mode (max 2)")
	fault := flag.Bool("fault", false, "inject deterministic failures")
	slow := flag.Bool("slow", false, "inject 5ms delay on IDs divisible by 10")
	dispatchOut := flag.String("dispatch-out", "", "optional file to save dispatch order")
	flag.Parse()

	events, total, malformed, err := parseFile(*file)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error reading file: %v\n", err)
		os.Exit(1)
	}

	start := time.Now()
	var res Result
	usedWorkers := *workers
	if *mode == "seq" {
		res = runSequential(events, total, malformed, *slow, *fault)
	} else {
		if usedWorkers > 2 {
			usedWorkers = 2
		}
		res = runConcurrent(events, total, malformed, usedWorkers, *slow, *fault)
	}
	elapsed := time.Since(start)

	if *dispatchOut != "" && len(res.DispatchLog) > 0 {
		_ = os.WriteFile(*dispatchOut, []byte(strings.Join(res.DispatchLog, "\n")+"\n"), 0644)
	}

	missing := missingIDs(events, res.Terminal)
	accountingOK := (res.Total == res.Malformed+res.Successful+res.Failed) && missing == 0 && res.Duplicates == 0
	status := "FAIL"
	if accountingOK {
		status = "PASS"
	}

	flagged := flaggedIPs(res.FailedLogin)
	topRes, topCount := topResources(res.FileAccess)

	fmt.Printf("Mode: %s (workers=%d)\n", *mode, usedWorkers)
	fmt.Printf("Total: %d\n", res.Total)
	fmt.Printf("Malformed: %d\n", res.Malformed)
	fmt.Printf("Valid: %d\n", res.Valid)
	fmt.Printf("Successful: %d\n", res.Successful)
	fmt.Printf("SuccessfulHighPriority: %d\n", res.SuccessfulHigh)
	fmt.Printf("Failed: %d\n", res.Failed)
	fmt.Printf("RetryAttempts: %d\n", res.RetryAttempts)
	fmt.Printf("LoginCount: %d\n", res.LoginCount)
	fmt.Printf("FailedLoginCounts: %v\n", res.FailedLogin)
	fmt.Printf("FlaggedIPs (>=5): %v\n", flagged)
	fmt.Printf("MostAccessedResources (%d): %v\n", topCount, topRes)
	fmt.Printf("DuplicateTerminalIDs: %d\n", res.Duplicates)
	fmt.Printf("MissingIDs: %d\n", missing)
	fmt.Printf("Accounting: %s\n", status)
	fmt.Printf("ExecutionTime: %.6f s\n", elapsed.Seconds())
}
