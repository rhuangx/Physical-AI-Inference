---
title: "00-01 Thor Setup & Profiling Toolkit"
---

# 00-01 Thor Setup & Profiling Toolkit

> **TL;DR**: what Thor is → power modes and clocks (and why they decide your numbers) → the profiling toolkit → baseline compute and memory-bandwidth ceilings that later posts compare against.

!!! note "Work in progress"
    This post is an outline. Sections fill in as measurements are taken on the device.

## Why this post exists

Every later number in this series, such as "this policy runs at X Hz", only means something if you know what hardware state it ran in, how it was timed, and what the hardware ceiling is. This post pins those down once, so later posts can link back here.

## 1. Thor at a glance

*Coming soon:* the hardware (GPU, CPU, unified memory, power envelope) from NVIDIA's datasheet, next to what I measure on my unit.

## 2. Power modes and clocks

*Coming soon:* `nvpmodel` modes, what `jetson_clocks` pins, and which power rails "power" refers to in this series.

## 3. The profiling toolkit

*Coming soon:* Nsight Systems, Nsight Compute, `torch.profiler`, and `tegrastats`: what question each one answers.

## 4. Baseline ceilings

*Coming soon:* measured matrix-multiply throughput by precision, and memory bandwidth.
