## CSP502 Lab Exercise 10 - Concurrent Log Analysis System (Parts A-E)

### Files:
- design.txt: Part A reasoning, complexity comparison, predictions, invariants
- generate.sh / validate.sh: Part B synthetic log generator & validator
- debug/worker_stats.c, debug/worker_stats_fixed.c: Part C original & fixed C programs
- main.go, main_test.go, go.mod: Part D/E Go monitor and tests
- data/small.log, data/large.log: Generated synthetic logs
- evidence/: Environment info, validation outputs, GDB/ASan reports, baseline source, test/race logs, performance data

## Build, Run, and Test Commands:

### 1. Generate and validate logs:
   ```
   chmod +x generate.sh validate.sh
   ./generate.sh 1000 data/small.log
   ./generate.sh 10000 data/large.log
   ./validate.sh data/small.log
   ./validate.sh data/large.log
   ```

### 2. Build and run Go monitor:
   ```
   go build -o monitor .
   ./monitor -file=data/small.log -mode=seq
   ./monitor -file=data/small.log -mode=conc -workers=4
   ./monitor -file=data/small.log -mode=conc -workers=4 -slow=true
   ./monitor -file=data/small.log -mode=conc -workers=4 -fault=true
   ```

### 3. Run tests and race detector:
   ```
   go test -v .
   go test -race .
   ```

### 4. Compile and run C debugging programs:
   ```
   cd debug
   gcc -g -O0 -fsanitize=address worker_stats.c -o worker_asan && ./worker_asan
   gcc -g -O0 -fsanitize=address worker_stats_fixed.c -o worker_fixed && ./worker_fixed
   ```
