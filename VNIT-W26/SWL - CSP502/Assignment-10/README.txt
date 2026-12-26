CSP502 Lab Exercise 10 - Concurrent Log Analysis System

Files:
- design.txt: Part A reasoning, complexity comparison, predictions, invariants
- generate.sh / validate.sh: Part B synthetic log generator & validator
- debug/worker_stats.c, debug/worker_stats_fixed.c: Part C original & fixed C programs
- main.go, main_test.go, go.mod: Baseline Go monitor and tests (Parts D-E)
- modified/main.go, modified/main_test.go: Part F priority-aware + bounded retry Go monitor and tests
- data/small.log, data/large.log: Generated synthetic logs
- evidence/: Environment info, validation outputs, GDB/ASan reports, baseline source, change record, comparison, dispatch log, test/race logs, performance data
- analysis.txt: Part G engineering judgment

Build, Run, and Test Commands:

1. Generate and validate logs:
   chmod +x generate.sh validate.sh
   ./generate.sh 1000 data/small.log
   ./generate.sh 10000 data/large.log
   ./validate.sh data/small.log
   ./validate.sh data/large.log

2. Build and run Baseline Go monitor:
   go build -o monitor .
   ./monitor -file=data/small.log -mode=seq
   ./monitor -file=data/small.log -mode=conc -workers=2 -fault=true
   ./monitor -file=data/small.log -mode=conc -workers=4 -slow=true

3. Build and run Part F Modified Go monitor:
   go build -o monitor_modified ./modified
   ./monitor_modified -file=data/small.log -mode=conc -workers=2 -fault=true -dispatch-out=evidence/dispatch.txt

4. Run tests and race detector (both Baseline and Modified):
   go test -v . ./modified
   go test -race . ./modified

5. Compile and run C debugging programs:
   cd debug
   gcc -g -O0 -fsanitize=address worker_stats.c -o worker_asan && ./worker_asan
   gcc -g -O0 -fsanitize=address worker_stats_fixed.c -o worker_fixed && ./worker_fixed
