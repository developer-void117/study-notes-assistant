# Lecture 1: Processes and Threads

A process is a program in execution. Each process has its own address space, which contains the code (text) segment, the data segment, the heap and the stack. The operating system keeps track of every process in a Process Control Block (PCB). The PCB stores the process state, the program counter, the CPU registers, scheduling information such as priority, memory-management information and the list of open files.

A process moves between five states: new, ready, running, waiting (blocked) and terminated. A process in the ready state is waiting only for the CPU, while a process in the waiting state is waiting for an event such as I/O completion.

A thread is the smallest unit of CPU scheduling. Threads of the same process share the code, data and open files, but each thread has its own stack, program counter and registers. Creating a thread is cheaper than creating a process because no new address space has to be set up.

---

# Lecture 2: Context Switching and System Calls

A context switch saves the state of the running process into its PCB and loads the saved state of the next process. Context switches are pure overhead because the CPU does no useful work for any process while switching. Typical context-switch times are a few microseconds.

A system call is the programmatic way a process requests a service from the kernel, for example reading a file or creating a process. A system call switches the CPU from user mode to kernel mode through a trap instruction. On Unix, fork() creates a new process that is a copy of the parent, and exec() replaces the process memory image with a new program.

A zombie process is a process that has terminated but whose parent has not yet called wait() to read its exit status. An orphan process is a process whose parent terminated first; on Unix, orphans are adopted by the init process.

---

# Lecture 3: CPU Scheduling

First-Come, First-Served (FCFS) runs processes in the order they arrive. It is simple but suffers from the convoy effect, where many short jobs wait behind one long CPU-bound job.

Shortest Job First (SJF) picks the process with the smallest next CPU burst. SJF is provably optimal for minimising the average waiting time, but the length of the next burst is not known in advance and must be predicted, usually with exponential averaging of previous bursts.

Round Robin (RR) gives each process a fixed time quantum, typically 10 to 100 milliseconds, and preempts it when the quantum expires. If the quantum is very large, Round Robin behaves like FCFS; if it is very small, the context-switch overhead dominates. Priority scheduling can cause starvation of low-priority processes, which is solved by aging: gradually increasing the priority of processes that wait for a long time.

---

# Lecture 4: Synchronization

A race condition occurs when several threads access shared data concurrently and the final result depends on the order in which they run. The part of the code that accesses shared data is called the critical section.

A correct solution to the critical-section problem must satisfy three requirements: mutual exclusion, progress and bounded waiting. Peterson's solution is a classic software solution for two processes.

A semaphore is an integer variable accessed only through two atomic operations, wait (P) and signal (V). A binary semaphore behaves like a mutex lock, while a counting semaphore can control access to a resource with several instances. A monitor is a high-level construct in which only one thread can be active at a time, and condition variables let threads wait inside the monitor.

---

# Lecture 5: Deadlocks

A deadlock can occur only if four conditions hold at the same time: mutual exclusion, hold and wait, no preemption, and circular wait. These four are known as the Coffman conditions.

Deadlock prevention breaks one of the four conditions, for example by requiring processes to request resources in a fixed global order, which rules out circular wait.

The Banker's algorithm avoids deadlock by granting a request only if the system stays in a safe state. A state is safe if there exists a sequence in which every process can obtain its maximum remaining need and finish using the resources still available. The Banker's algorithm was proposed by Edsger Dijkstra.

---

# Lecture 6: Memory Management and Virtual Memory

Paging divides physical memory into fixed-size frames and logical memory into pages of the same size. The page table maps page numbers to frame numbers. Paging eliminates external fragmentation but can cause internal fragmentation in the last page of a process.

The Translation Lookaside Buffer (TLB) is a small, fast hardware cache of recent page-table entries. A TLB hit avoids an extra memory access for the page-table lookup.

Virtual memory lets a process run even if only part of it is in physical memory. A page fault occurs when a process accesses a page that is not currently in memory. Thrashing happens when a system spends more time paging than executing, usually because processes do not have enough frames for their working sets.

Common page-replacement algorithms are FIFO, Optimal and Least Recently Used (LRU). FIFO can suffer from Belady's anomaly, where giving a process more frames increases the number of page faults. The Optimal algorithm replaces the page that will not be used for the longest time, but it requires future knowledge, so it is used only as a benchmark.
