"""Generate a small sample course-notes PDF to try ingestion (and later eval) with.

Usage:  python scripts/make_sample_pdf.py [output.pdf]
Requires the dev dependency `reportlab`.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

PAGES = [
    (
        "Lecture 1: Processes and Threads",
        "A process is a program in execution. Each process has its own address space, "
        "which contains the code, data, heap and stack segments. The operating system "
        "keeps track of every process in a Process Control Block (PCB), which stores the "
        "process state, program counter, CPU registers, scheduling information and the "
        "list of open files.\n\n"
        "A thread is the smallest unit of CPU scheduling. Threads of the same process "
        "share the address space and open files, but each thread has its own stack, "
        "program counter and registers. Creating a thread is cheaper than creating a "
        "process because no new address space is needed.\n\n"
        "A context switch saves the state of the running process into its PCB and loads "
        "the state of the next process. Context switches are pure overhead: the CPU does "
        "no useful work for any process while switching.",
    ),
    (
        "Lecture 2: CPU Scheduling",
        "First-Come, First-Served (FCFS) runs processes in arrival order. It is simple but "
        "suffers from the convoy effect, where short jobs wait behind one long job.\n\n"
        "Shortest Job First (SJF) picks the process with the smallest next CPU burst. SJF is "
        "provably optimal for minimising average waiting time, but the length of the next "
        "burst must be predicted, usually with exponential averaging.\n\n"
        "Round Robin (RR) gives each process a fixed time quantum, typically 10 to 100 "
        "milliseconds. If the quantum is very large, RR behaves like FCFS; if it is very "
        "small, the context-switch overhead dominates.",
    ),
    (
        "Lecture 3: Deadlocks",
        "A deadlock can occur only if four conditions hold at the same time: mutual "
        "exclusion, hold and wait, no preemption, and circular wait. These are known as "
        "the Coffman conditions.\n\n"
        "The Banker's algorithm avoids deadlock by granting a request only if the system "
        "stays in a safe state, meaning there is some order in which every process can "
        "finish with the resources still available.\n\n"
        "Deadlock prevention breaks one of the four conditions, for example by requiring "
        "processes to request resources in a fixed global order, which rules out circular wait.",
    ),
]


def main() -> None:
    """Write the sample PDF."""
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/samples/os_notes.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(out), pagesize=A4)
    _, height = A4
    for title, body in PAGES:
        pdf.setFont("Helvetica-Bold", 14)
        pdf.drawString(50, height - 60, title)
        pdf.setFont("Helvetica", 11)
        y = height - 90
        for paragraph in body.split("\n\n"):
            for line in textwrap.wrap(paragraph, 88):
                pdf.drawString(50, y, line)
                y -= 15
            y -= 12
        pdf.showPage()
    pdf.save()
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
