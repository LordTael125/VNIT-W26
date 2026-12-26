#include <stdio.h>

void updateStats(int stats[], int size, int workerID, int *rejected) {
    if (workerID < 0 || workerID >= size) {
        (*rejected)++;
        return;
    }
    stats[workerID]++;
}

int main() {
    int stats[4] = {0, 0, 0, 0};
    int rejected = 0;
    int workers[] = {0, 1, 2, 3, 4, 1};
    for (int i = 0; i < 6; i++)
        updateStats(stats, 4, workers[i], &rejected);
    for (int i = 0; i < 4; i++)
        printf("Worker %d: %d\n", i, stats[i]);
    printf("Rejected updates: %d\n", rejected);
    return 0;
}
