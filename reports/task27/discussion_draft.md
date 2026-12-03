# Task 27 — Discussion Draft
## AVID V2: Interpretation, Robustness and Limitations

### 1. Main findings

The AVID V2 results indicate that adaptive decoding can improve performance under the tested structured-noise conditions. In the held-out multi-pair experiments, the reported mean logical error rates for avid_r2d2 were 6.42% (L256), 6.28% (L512), and 6.25% (L1024). These correspond to reported reductions relative to the labels-off condition of 10.1%, 12.0%, and 12.4%, respectively.

These findings support a conditional claim: adaptation can be beneficial under the tested noise conditions. They do not establish that adaptation improves decoding in every noise regime.

### 2. Dependence on the noise regime

The hot-pair results show substantial gains for the tested adaptive controller. However, the hot-single results show that adaptation can also degrade performance. This adverse result is important and must remain visible in the manuscript.

The results therefore motivate a regime-dependent interpretation rather than a universal claim of improvement. The controller's benefit depends on the noise pattern and on whether its observations provide enough information for a reliable update.

### 3. Syndrome ambiguity and logical information

A syndrome does not always uniquely identify the underlying physical fault or logical class. Distinct errors can produce the same syndrome while belonging to different logical classes.

The project includes an opposite-logical-class fixture and work on exact coset/oracle calculations. These provide a basis for discussing the limits of syndrome-only inference. Exact-oracle claims must, however, be restricted to the code distance and cases for which the implementation and tests have actually been verified.

### 4. Calibration and evidence boundaries

Labeled calibration is intended as a separately identified, optional mode. It must not be described as a live logical-bit oracle or as information available to ordinary online decoding.

Any claimed calibration benefit must be accompanied by its measurement-shot cost, elapsed time, delay, train/test separation and fallback behavior. Independent validation is still required before making a broad scientific claim.

### 5. Timing and RTL evidence

The available timing and HAL records must be labeled by their actual evidence source and version. Simulation-derived RTL cycle counts are not measurements of physical FPGA timing.

The V1 QEMU/HAL records must not be presented as V2 d=5 or readout evidence. Delay and recovery claims require the relevant run data, timebase, injected delay and recovery measurements.

### 6. d=5, readout and delay scope

The available records reviewed for this draft do not yet establish verified V2 d=5 and readout results. Until the raw outputs and corresponding run identifiers are located and checked, no d=5 or readout performance claim should be made.

Likewise, delay claims should be limited to experiments with traceable injected-delay and recovery measurements. Missing evidence must be recorded as a limitation, not replaced with an assumption.

### 7. Limitations and conclusion

The current evidence supports a conditional account of adaptive decoding under selected structured-noise conditions, while also showing adverse single-qubit cases. The interpretation is limited by the need for traceable figure source data, independent reruns, verified d=5/readout evidence, and complete delay measurements.

The final manuscript should report both positive and adverse results, identify the exact experiment behind each figure and table, and distinguish software simulation, RTL simulation and physical hardware evidence.

## Items requiring verification before approval

- [ ] Map every manuscript figure and table to its raw CSV/JSON and run ID.
- [ ] Confirm whether V2 d=5 experiments passed and preserve their raw outputs.
- [ ] Confirm readout experiment configuration and results.
- [ ] Validate d=5 coset/oracle assumptions, or explicitly limit the exact oracle claim to d=3.
- [ ] Record injected delay, timebase and recovery measurements.
- [ ] Obtain independent rerun results and the pre-registered statistical analysis.
- [ ] Update the limitations ledger and obtain the required review.
