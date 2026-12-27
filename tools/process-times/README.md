# How long our own work takes

`times.py` tells how long the processes of this project really take, such as one turn of a fit or a release, each split into its stages. It runs nothing: the times come from the systemd journal, which already holds every run that was started in a scope of its own (`systemd-run --user --scope`). The wait in a queue does not count.

```sh
tools/process-times/times.py
```

Compare two versions of a process by their medians here, after a change that should make it faster.

## Add a process

Add it to `processes.toml`, with a pattern that finds its command. To split it into stages, let the program itself say where it is:

```sh
systemd-cat -t process-stage echo "start VERSION"   # a commit, or a hash of the script
systemd-cat -t process-stage echo compile           # a stage begins
systemd-cat -t process-stage echo done              # the run reached its end
```

A run with marks counts only when it reached `done`. A run without marks counts unless it was stopped or took less than a third of the usual time, which is how a run that broke off looks.

## How well an agent knows these times

`tasks/` holds tasks for the time awareness bench of PengVIn (`tools/time-awareness-bench` in that repository, whose README tells how to run one). An agent reads only the code of our processes and estimates their times. The real times come from here, so they move when a process gets faster:

```sh
tools/process-times/times.py truth tools/process-times/tasks/fit-and-release.toml PENGVIN/tools/time-awareness-bench/bench.py
```
