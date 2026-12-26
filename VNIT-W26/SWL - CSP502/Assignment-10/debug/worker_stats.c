#include <stdio.h>

void updateStats(int stats[], int workerID) {
    stats[workerID]++;
}

int main() {
    int stats[4] = {0, 0, 0, 0};
    int workers[] = {0, 1, 2, 3, 4, 1};
    for (int i = 0; i < 6; i++)
        updateStats(stats, workers[i]);
    for (int i = 0; i < 4; i++)
        printf("Worker %d: %d\n", i, stats[i]);
    return 0;
}
