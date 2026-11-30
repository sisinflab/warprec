# CHANGELOG

<!-- version list -->

## v2.3.1 (2026-11-30)

### Bug Fixes

- The best model of a search loads from remote storage, its checkpoint opened on the filesystem the
  search kept it in
  ([`5768e61`](https://github.com/sisinflab/warprec/commit/5768e610d64e3e3b44481f9ff56eda0eac12d949))

### Documentation

- Guide 12 is titled Cross-Paradigm Benchmarking, folder, notebook and docs page included
  ([`8b432d0`](https://github.com/sisinflab/warprec/commit/8b432d05ee71285cbd6d446618c4aec789739f73))

- Guide 18 follows the paper: a compute-heavy LightGCN, four CPUs per trial, DDP for both models,
  and no swarm section
  ([`77ded78`](https://github.com/sisinflab/warprec/commit/77ded78f28318a18112d09c54da81fae0c7cd26e))

- Guide 18 gives each DDP worker the four CPUs a single-GPU trial has
  ([`078a234`](https://github.com/sisinflab/warprec/commit/078a234ec678250c09a73cbd9670e8c309e82a7a))

- Guide 18 has Ray Train collect reports every 0.1 seconds, as its epochs are shorter than the
  default 2
  ([`9cfd5b1`](https://github.com/sisinflab/warprec/commit/9cfd5b1dca057c2e58d8e2eaa37d5e2ab43455b1))

- Guide 18 is run on two RTX 4090 and explains what packing, ASHA and DDP buy on MovieLens-100K, and
  why
  ([`ffdd84a`](https://github.com/sisinflab/warprec/commit/ffdd84acbf2df8b3fc5b80adf4a499a21b0fdd0e))

- Guide 18 tunes BPR and LightGCN on two GPUs, packing trials, pruning with ASHA, training with DDP
  and running a swarm, with the time and energy of each
  ([`6a8a847`](https://github.com/sisinflab/warprec/commit/6a8a84741b069b973dfead6a235b5666160928a4))

- The custom models guide runs the design configuration on Ray through the train pipeline, with the
  same results
  ([`ce3f881`](https://github.com/sisinflab/warprec/commit/ce3f881c7383e51ffad0449dccbd3193ba6b2600))

- The evaluation guide compares seven models across families on one split and counts what each
  correction keeps significant
  ([`9cf91ca`](https://github.com/sisinflab/warprec/commit/9cf91cae8bb9fb983b84c9d7274b7498d3bf3140))

- The guide tables mention the new sections of guides 12, 15 and 17
  ([`ff6860c`](https://github.com/sisinflab/warprec/commit/ff6860c56ca424513b50ecd3be21deec0b1e0e0d))

- The guides are named after what they show, folders and notebooks included, guides 12, 15 and 17
  after the use cases they end on
  ([`92804c0`](https://github.com/sisinflab/warprec/commit/92804c07b3c1a2aea2193a764829a25e059496dc))

- The serving guide checks a served model against its run: every list identical, re-ranker included,
  and the same nDCG, where scoring by hand is not
  ([`1a2a975`](https://github.com/sisinflab/warprec/commit/1a2a975a9e57cf04461575557e9f731093ef3964))


## v2.3.0 (2026-10-30)

### Documentation

- The BPR page documents neg_samples and what more negatives did on MovieLens-100K
  ([`6c23b58`](https://github.com/sisinflab/warprec/commit/6c23b58f61e44cac28c8920a1b7c46e24894965e))

- The DGCF, EGCF, ESIGCF, LightCCF, LightGCL, LightGCN, LightGCN++ and MixRec pages document
  neg_samples
  ([`7f79fa4`](https://github.com/sisinflab/warprec/commit/7f79fa4102afcf894a2cb46f3bdbc07148a0e088))

- The knowledge-aware pages document neg_samples for CKE, KGAT, KGCN, KGIN, RippleNet, KaHFM and
  KGFlex
  ([`5940693`](https://github.com/sisinflab/warprec/commit/5940693af87a667839052e15d395174d7a0fa956))

- The multimodal and ConvNCF pages document neg_samples
  ([`7fe6db5`](https://github.com/sisinflab/warprec/commit/7fe6db5d67ada6e0e7fc7a76a98c36a755ba4804))

- The NGCF, PAAC, SGL, SimGCL, SimRec, UltraGCN and XSimGCL pages document neg_samples
  ([`b7856c5`](https://github.com/sisinflab/warprec/commit/b7856c567e502bba2dc27c8b8209c26401ff9596))

### Features

- BPR takes neg_samples, the negatives each positive is contrasted with, averaging its loss and
  their regularization over them
  ([`66ba6ea`](https://github.com/sisinflab/warprec/commit/66ba6ea22f5d06960ff6ac65194255cf2c47a532))

- CKE, KGAT, KGCN, KGFlex, KGIN, KaHFM and RippleNet take neg_samples, the negatives each positive
  is contrasted with
  ([`c0aa9ad`](https://github.com/sisinflab/warprec/commit/c0aa9ade5681a1c698bd5277c8be7b82bb52b8d1))

- DGCF, EGCF, ESIGCF, LightCCF, LightGCL, LightGCN, LightGCN++ and MixRec take neg_samples, the
  negatives each positive is contrasted with
  ([`636a126`](https://github.com/sisinflab/warprec/commit/636a12641de19e02f86f0b2df2b152c8d36830a1))

- FREEDOM, LATTICE, MGCN, MMGCN, VBPR and ConvNCF take neg_samples, the negatives each positive is
  contrasted with
  ([`bd150f6`](https://github.com/sisinflab/warprec/commit/bd150f6f8c3ee9f97b56271dd163fd55fb36612d))

- NGCF, PAAC, SGL, SimGCL, SimRec, UltraGCN and XSimGCL take neg_samples, the negatives each
  positive is contrasted with
  ([`5af9b13`](https://github.com/sisinflab/warprec/commit/5af9b13e9fdea79bacdbc6474d39b6684dd4f549))

- Pairwise models score and regularize a row of negatives through shared helpers, dot_scores and the
  negatives argument of EmbLoss
  ([`aab1d6b`](https://github.com/sisinflab/warprec/commit/aab1d6b316af55e5dcabace1b5764ba98cc976f0))

- The contrastive loader draws several negatives per positive when asked, a row of them per triplet,
  and one as before by default
  ([`fefcad5`](https://github.com/sisinflab/warprec/commit/fefcad50d61319580cfb36688e02d60e53237806))


## v2.2.9 (2026-10-30)

### Bug Fixes

- The sequential loaders read the dataset from the Ray object store again instead of copying it into
  every trial, which cost each trial about 20 bytes of memory per training interaction
  ([`f4f8482`](https://github.com/sisinflab/warprec/commit/f4f8482bf8febcce19c98a9af81e1a9c1678775e))


## v2.2.8 (2026-10-23)

### Bug Fixes

- A data preparation stopped by Ray's memory monitor ends the run with an error saying so, instead
  of being retried until the job's time runs out
  ([`3e16529`](https://github.com/sisinflab/warprec/commit/3e165291228813cb647b38f9941d495dcd25201c))

- The sequential loaders copy the arrays they read at random out of the Ray object store, so a trial
  on a dataset Ray keeps on disk no longer reads the disk for every sample
  ([`84a2e7d`](https://github.com/sisinflab/warprec/commit/84a2e7d0b1e0791efa2dc585e5c6b84ace2bc436))


## v2.2.7 (2026-10-21)

### Bug Fixes

- A trial spread over several workers saves every worker's random state with its checkpoints and
  each worker restores its own, so a resumed multi-GPU trial draws the samples an uninterrupted one
  would
  ([`5b109da`](https://github.com/sisinflab/warprec/commit/5b109da293637779a8e5cc9c972349b27e97a12e))

### Documentation

- The pause and resume and general pages say multi-worker trials restore every worker's random state
  ([`61f862a`](https://github.com/sisinflab/warprec/commit/61f862af41e6077c12729fb446845995f066e986))

- The search space section says how combinations a model refuses are skipped or replaced before a
  trial is launched
  ([`f6b0273`](https://github.com/sisinflab/warprec/commit/f6b027330936c8179bd8d875d5df0e2d0b4f93ba))

### Performance Improvements

- Evaluation, written recommendations and the estimate pipeline mask seen items with tensors on the
  scoring device instead of slicing the training matrix with scipy on the host for every batch
  ([`bc5dfa0`](https://github.com/sisinflab/warprec/commit/bc5dfa0e47e194028f81d12242edf792250d05f0))

- Searches skip the combinations of hyperparameters their model refuses before launching a trial for
  them, and the model-based searchers learn from them and sample another instead
  ([`de218f2`](https://github.com/sisinflab/warprec/commit/de218f2dc4cc9124616021d4749e96521a55940a))


## v2.2.6 (2026-10-21)

### Bug Fixes

- A re-ranker never places a masked item, such as one the user has already seen, above an item that
  can still be recommended
  ([`51b67f4`](https://github.com/sisinflab/warprec/commit/51b67f4c5c51645b079a67fde43cb3f2ad360c9a))

- General.gpu_deterministic makes GPU trials bitwise reproducible, so a resumed trial ends with the
  weights of an uninterrupted one
  ([`eb3ce79`](https://github.com/sisinflab/warprec/commit/eb3ce7961191616f32b1fc8bb3ecbff4e7951d96))

- MMR and Calibration re-rank scores computed on a GPU, which failed on a device mismatch with their
  item features
  ([`3d505b3`](https://github.com/sisinflab/warprec/commit/3d505b3b98fae367ba78612ffe4c09e499d8e33e))

- Multimodal models are retrained after cross-validation with their item features, which the
  retraining did not pass them
  ([`dc86136`](https://github.com/sisinflab/warprec/commit/dc86136ed1318dc71e43d237f1fa24bc254917b5))

- Saved models carry the evaluation seed and, with side information, the item features and
  interaction values a re-ranker reads
  ([`2b990b9`](https://github.com/sisinflab/warprec/commit/2b990b92edf171efe7ac8afa89b7c9ed046b3702))

- Serving breaks ties, masks seen items and re-ranks with the same code as offline evaluation, from
  the seed the checkpoint records, and an endpoint can configure a re-ranker
  ([`988e417`](https://github.com/sisinflab/warprec/commit/988e417c061ab55af7fbed875c11153ff02bd2f9))

- STAN, CKE, KGCN, KGAT, VBPR, TwoTower and gSASRec are served from their checkpoint alone
  ([`fce2689`](https://github.com/sisinflab/warprec/commit/fce268956037e4bb79c950de58e770930ee1bf26))

- The number of concurrent trials is computed from the live nodes that match the label selector and
  can host a worker, a trial no node can host stops the search at once, swarm searches share the
  cluster equally, and a restored search takes the number computed for the cluster it resumes on
  ([`8814750`](https://github.com/sisinflab/warprec/commit/8814750b3fb39ce81e35cc7c7dbc485ebf24c9fb))

- The swarm pipeline no longer warns that it is experimental
  ([`83e5cd2`](https://github.com/sisinflab/warprec/commit/83e5cd2581ab2575bd381aa8eb1d70ffe8842853))

- The train and swarm drivers never hold the datasets or the models: the data task writes the splits
  and keeps each dataset in the object store, and one task per model builds, evaluates and writes
  the best model on the cluster, sending it to the driver only for a callback that receives it
  ([`89a63ac`](https://github.com/sisinflab/warprec/commit/89a63ac89751355b6524b0b1a884b6aaea51334f))

- The train and swarm pipelines evaluate the best model on the test set with the configured
  re-ranker, so the results they report are those of the lists they write
  ([`7a60c7b`](https://github.com/sisinflab/warprec/commit/7a60c7b79ab03f380ca3287026d2a53f1809392b))

- The trainer takes datasets already in the Ray object store by reference, so a search no longer
  stores them again
  ([`6291363`](https://github.com/sisinflab/warprec/commit/6291363deb0db968371587566f6c24a19d867d15))

### Documentation

- Every model family is listed as served from its checkpoint alone
  ([`2678900`](https://github.com/sisinflab/warprec/commit/2678900fbe0788530fa975697fcf97d2eb35ed2b))

- General.gpu_deterministic is documented with what it costs, what it buys for resumed GPU trials,
  and that it does not invalidate a resume
  ([`78ac8f2`](https://github.com/sisinflab/warprec/commit/78ac8f2ad70ea8d42b6b90f5ae9114255379d530))

- The callback page says the best model reaches the driver only for a callback that receives it, and
  the resume page that the best model is rebuilt on the cluster
  ([`b69bfa7`](https://github.com/sisinflab/warprec/commit/b69bfa7a236aabead258386bca7d5959c5e287ef))

- The configuration and swarm pages say how the number of concurrent trials is computed, shared by
  the swarm's searches and recomputed on resume
  ([`5fd19fe`](https://github.com/sisinflab/warprec/commit/5fd19fe1723e038380d314d73b90d1daa11af172))

- The README and the documentation give the counts the registries hold: 87 algorithms, 45 metrics in
  9 families and 21 data strategies
  ([`2e48db4`](https://github.com/sisinflab/warprec/commit/2e48db46f4c4d36c78f37c444e451c309bf687b5))

- The README and the documentation home no longer claim a Spark backend, which general.backend does
  not accept
  ([`7efbb9b`](https://github.com/sisinflab/warprec/commit/7efbb9b7edcac8a9e5aaf901450bc4a200266d41))

- The README lists every statistical test and correction WarpRec implements, as the architecture
  page does
  ([`04072da`](https://github.com/sisinflab/warprec/commit/04072da711fc82d93b55b234c2bbcfe9471cd368))

- The serving configuration documents the rerank key, and the serving page says how served lists
  break ties and re-rank like the run
  ([`c6752d7`](https://github.com/sisinflab/warprec/commit/c6752d71095ef61ca983f88b2a04946e13833d07))

### Refactoring

- Evaluation and written recommendations take their top k through one shared ranking call, and a
  re-ranker can be built from item features and histories without a dataset
  ([`b25c7ee`](https://github.com/sisinflab/warprec/commit/b25c7ee5b7fcb598d9c0ec87e4794736b7575d26))

- The tie break drops the earlier implementation left unreachable after its return
  ([`9003146`](https://github.com/sisinflab/warprec/commit/900314655c39ce2ed0ccaf2c11d93b11e93d9002))

### Testing

- A served list is the list the run wrote, with and without a re-ranker
  ([`88d28a5`](https://github.com/sisinflab/warprec/commit/88d28a5be81273f0854b3ef675d5887e738dbc77))

- The resume exactness test also runs on a CUDA GPU with general.gpu_deterministic, and checks the
  flag reaches the trial
  ([`8dd7cdf`](https://github.com/sisinflab/warprec/commit/8dd7cdf6ca9d4294095c7b9967a1697941d37169))


## v2.2.5 (2026-10-21)

### Bug Fixes

- A best model that cannot be built no longer loses its finished search: the search is recorded
  first, the model is marked failed_load, the run carries on and exits with status 1, and resuming
  it builds the model without searching again
  ([`c7313f4`](https://github.com/sisinflab/warprec/commit/c7313f4f21e1b132e67b19393aed1f531d10d6a0))

- A search whose trials all failed ends as failed and names the first trial's error, and its best
  model only comes from a trial with a finite score and, for an iterative model, a checkpoint
  ([`88424d9`](https://github.com/sisinflab/warprec/commit/88424d91a6c74fae08a031ebfbec6413e0fc9adc))

- Checkpoints that carry the LightCCF scoring cache load without it, so a search that ended in that
  error resumes without training again
  ([`03bf3f5`](https://github.com/sisinflab/warprec/commit/03bf3f5ad95a70346a1e45a8cbd5c6e31379ecd6))

- LightCCF with n_layers 0 keeps the embeddings it caches while scoring out of its checkpoints, so
  its best model loads after the search
  ([`aa50bc8`](https://github.com/sisinflab/warprec/commit/aa50bc84c4f8e0c622c1475271144cb7a12a9fb4))

- Swarm runs load the custom modules in the task that runs each model's search, so a custom model
  can be swarmed
  ([`58ef8d3`](https://github.com/sisinflab/warprec/commit/58ef8d3aa30b0d7aebfef4a5c1ee847715babf5f))

### Documentation

- The pause and resume page lists the failed_load state and what resuming does with each state
  ([`56d40e0`](https://github.com/sisinflab/warprec/commit/56d40e06d59b429d2d09164e74659578f750e186))


## v2.2.4 (2026-10-15)

### Bug Fixes

- The time report gives the seconds spent reading, filtering, splitting and building each data
  structure, measured inside the data preparation task
  ([`dc0e7f2`](https://github.com/sisinflab/warprec/commit/dc0e7f27647f62f550573df6045017df439b86ba))

- Trials with eval_every_n above 1 no longer fail: they report, checkpoint and time only the epochs
  they validate, and always validate their last
  ([`1673d7c`](https://github.com/sisinflab/warprec/commit/1673d7cd65418e88c05fee7a5113e6b8f03395d2))

### Build System

- Ruff checks pylint's errors, warnings and size limits in place of pylint, with the existing
  exceptions marked in place
  ([`6802786`](https://github.com/sisinflab/warprec/commit/6802786db0fcd37e943ffac23be44163db02a0e9))

### Code Style

- The code drops the pylint directives nobody reads any more
  ([`0ee4c9a`](https://github.com/sisinflab/warprec/commit/0ee4c9ad2801c929ced548a4f289f01bc942970b))

### Continuous Integration

- Linting runs pre-commit alone with its hook environments cached, without Poetry or the project,
  with bandit from its own hook and pylint dropped
  ([`1db984d`](https://github.com/sisinflab/warprec/commit/1db984dee16a4817d364383387e2f377f4801c65))

### Testing

- The suite keeps the reproducibility, data structure, model output and metric value tests and runs
  in seconds, without Ray, serving or the pipelines
  ([`93de626`](https://github.com/sisinflab/warprec/commit/93de626ebabb3875b88f490e2ccea99932ce0223))


## v2.2.3 (2026-10-15)

### Bug Fixes

- Every epoch of a trial reports to Ray Tune its train-only time, its validation time, its training
  samples and throughput, and the trial's setup
  ([`52377f1`](https://github.com/sisinflab/warprec/commit/52377f142e86bcea31c1163751d2ec11eed75e57))

- Every split and the UserHeadN and UserTailN filters return their rows in file order, so a later
  validation split, the sequential models and the first and last duplicate policies break ties by
  the file after a random split too
  ([`bcba2b4`](https://github.com/sisinflab/warprec/commit/bcba2b4a7f7adba77bbe3c0a7fb601c9802b03f3))

- Models the swarm optimises at once each run their own trials, instead of trials running another
  model's search with their hyperparameters
  ([`5dbb40e`](https://github.com/sisinflab/warprec/commit/5dbb40e039db8f7140c1a9cd2eb8eadd0b922b94))

- Sequential models see a user's same-second interactions in file order, and without timestamps the
  whole history in file order, on pandas and polars alike
  ([`61c8a74`](https://github.com/sisinflab/warprec/commit/61c8a74e15006cee11736d0c176c730e94c0f773))

- Temporal_leave_k_out holds out the later of two rows sharing a user's latest timestamp, as
  temporal_holdout does, on pandas and polars alike
  ([`50840ad`](https://github.com/sisinflab/warprec/commit/50840adc041775dcc94a852aa80e69d158c7d403))

- The estimate pipeline counts fetching each training batch in its time, so its train epoch estimate
  matches a real epoch's train-only time
  ([`19e165e`](https://github.com/sisinflab/warprec/commit/19e165ef6c76e9152ec66055dc8a879204f189a0))

- The time report gives the best trial's setup, train-only, validation and per-epoch times and
  throughput, every trial's means, the cross-validation retraining's train-only time and Ray Tune's
  overhead
  ([`0ae1a3e`](https://github.com/sisinflab/warprec/commit/0ae1a3edfde7aacca3a9827d8d31958db26717b1))

- The time report writes every duration as a number of seconds, and reads the h:mm:ss durations of
  an older report back as seconds
  ([`eb5b979`](https://github.com/sisinflab/warprec/commit/eb5b979d173321534c8c98447ea1134c86967607))

- The time report's evaluation and inference times are read from a monotonic clock once the GPU has
  finished its work
  ([`e14a505`](https://github.com/sisinflab/warprec/commit/e14a5055c3050874f9229336ca4efd5793be8f3a))

- UserTailN keeps the later of two rows sharing a user's timestamp, so the last N interactions are
  the most recent ones in file order
  ([`dd3a298`](https://github.com/sisinflab/warprec/commit/dd3a298ee29e60577b85695d679815888fad4380))

### Documentation

- The guides show temporal order breaking ties by file position, the time report's plain seconds and
  new columns, and the per-epoch timing in progress.csv
  ([`2b09cd7`](https://github.com/sisinflab/warprec/commit/2b09cd7b612720da74035169cd8c31c9a3e7379f))

- The time report page says what each column covers for a trial resumed after a pause, whose
  time_total_s Ray Tune restarts
  ([`ccce3c0`](https://github.com/sisinflab/warprec/commit/ccce3c0463cc6f197609dbf5bc5eac47bbf00951))

### Testing

- A resumed trial reports the epoch its pause fell on with the paused session's setup and every
  later epoch with its own
  ([`5ef0968`](https://github.com/sisinflab/warprec/commit/5ef0968698e65e858d8fb40a173e4d2507e2bb33))


## v2.2.2 (2026-10-15)

### Bug Fixes

- A run measured by CodeCarbon waits until every node's tracker measures before it prepares its
  data, so the whole run is measured
  ([`8750cb4`](https://github.com/sisinflab/warprec/commit/8750cb45f32116663c1412a4fafb7deb599cbe8f))

- CodeCarbon's machine tracking measures every Ray node for the whole run, one row per node, instead
  of the head node once per trial
  ([`8a70f45`](https://github.com/sisinflab/warprec/commit/8a70f453058dd5e4073e10ebcd32f6371d03a776))

- CodeCarbon's process tracking delivers each trial worker's row through Ray, labelled with its
  node, trial and rank, charging only the GPUs Ray assigned to it
  ([`798869e`](https://github.com/sisinflab/warprec/commit/798869ecb2fc2f7b4014f1f7d2522382c2d9fce4))

### Documentation

- Guide 11 shows CodeCarbon's per-node row, and the dashboard page says experiment_id names the host
  and its IP address, to clear before sharing
  ([`8e88cc0`](https://github.com/sisinflab/warprec/commit/8e88cc0f712c81741b70afe8197520012b8f9b7e))


## v2.2.1 (2026-10-14)

### Bug Fixes

- A metric reports its results under the name it is registered under, not its class name
  ([`6759da6`](https://github.com/sisinflab/warprec/commit/6759da614a90f8e130d2a53ded73cbc1b0a9592a))

- A section another pipeline reads is no longer reported when a configuration is loaded, while a key
  inside it that no pipeline reads still is
  ([`9bfddad`](https://github.com/sisinflab/warprec/commit/9bfddad5c8a989cc5ed1b843ef0cd12849113df9))

- A stash entry named like a parameter WarpRec or the configuration sets for a configured metric is
  refused instead of silently setting it
  ([`c3e7dab`](https://github.com/sisinflab/warprec/commit/c3e7dabd3641f880c210155c0af53828593578f4))

- CodeCarbon process tracking writes the CPU and RAM utilization and the RAM used it sampled while
  the trial trained instead of 0
  ([`75bf716`](https://github.com/sisinflab/warprec/commit/75bf7163352a4461ff75d2d176e249f691feb2bd))

- Loading a configuration logs every key WarpRec does not read, with its dotted path and the closest
  key it does read
  ([`92b138f`](https://github.com/sisinflab/warprec/commit/92b138f9f6afe53fd90607476cd5da8956b46038))

### Continuous Integration

- The workflows run on Ubuntu 26.04, and the cached environment is keyed on the runner image and the
  exact Python version
  ([`6c0afde`](https://github.com/sisinflab/warprec/commit/6c0afdef87bf219dc15432e2d30f42c1d8ed0d90))

- The workflows use the Node.js 24 releases of actions/checkout, actions/setup-python and
  actions/cache
  ([`7b6e986`](https://github.com/sisinflab/warprec/commit/7b6e986bbfce0df1637a80a08057870101e8f301))

### Documentation

- The reference configuration drops writer.setup_experiment and writer.split.labels, which WarpRec
  no longer reads
  ([`4e7812b`](https://github.com/sisinflab/warprec/commit/4e7812bd6613317e28c13c6218e92498f49c6e95))

- The writer page says split files keep the columns they were read with, instead of asking for
  reader labels to be mirrored in the writer
  ([`54da9f7`](https://github.com/sisinflab/warprec/commit/54da9f7d5b001e70d416bbf537e1f7e1e4fc22e0))


## v2.2.0 (2026-10-14)

### Documentation

- The Errors page lists every WarpRec error, when it is raised, its fields, what an earlier except
  still catches, catching across Ray and the --debug flag of warprec.run and warprec.serve
  ([`7984ab0`](https://github.com/sisinflab/warprec/commit/7984ab00a40cb25eb14a67663316aa8551aaedb1))

- The guides catch ConfigurationError, RegistryError, ModelError, DataNotFoundError and
  CheckpointError and show their per-key messages and name suggestions
  ([`74aa264`](https://github.com/sisinflab/warprec/commit/74aa264d0d3c6319b68601bab6ef8dd56494ef4f))

### Features

- A custom module that cannot be imported raises CustomModuleError, an unknown evaluation strategy
  EvaluationError, and invalid parameters of a model without its own validation, in a trial too, a
  ConfigurationError naming each key
  ([`271842d`](https://github.com/sisinflab/warprec/commit/271842daa3f873d1d676c184f9d8de7b862d0c10))

- An unknown registered name raises RegistryError that suggests the closest name, and invalid model
  parameters raise a ConfigurationError naming each key
  ([`de05afa`](https://github.com/sisinflab/warprec/commit/de05afaefbffd0c87cb5ce80c38966c023996ba3))

- Loading an invalid configuration file raises one ConfigurationError listing every invalid key and
  its message
  ([`1469b06`](https://github.com/sisinflab/warprec/commit/1469b063e672f25e8cf4185c6d8ee7a7b78019c2))

- The configuration validators raise ConfigurationError, RegistryError suggesting the closest name
  for an unknown model, filter, metric, optimizer, scheduler, search algorithm, re-ranker or
  similarity, and DataNotFoundError for a missing file
  ([`6ca1441`](https://github.com/sisinflab/warprec/commit/6ca144103f6aef6787215cb1b91e99cd93523139))

- Warprec.errors gives every error a user can fix a WarpRecError class that is also the built-in
  exception it replaces
  ([`1c0b2a8`](https://github.com/sisinflab/warprec/commit/1c0b2a82c187a0ecedbdc1300d113fefbf8b9575))

- Warprec.run and warprec.serve print a WarpRec error as one line without a traceback and exit with
  status 1, and --debug shows the traceback
  ([`6a52f20`](https://github.com/sisinflab/warprec/commit/6a52f2040590734678d87004e13ce8f8bda5d6a5))

### Refactoring

- KGAT built without its interactions raises ModelError like the other knowledge-aware models
  ([`e2b0931`](https://github.com/sisinflab/warprec/commit/e2b09311875780fbd520bcc9c8c6272e4061bd63))

- Metrics and the evaluator raise EvaluationError, ExtensionError for a custom metric breaking its
  contract, and ConfigurationError for mismatched multi-objective lists
  ([`53ee869`](https://github.com/sisinflab/warprec/commit/53ee869113c7a9c726f87dc65c37d2da402de4ac))

- Models raise ModelError, CheckpointError for a checkpoint of another model, ConfigurationError for
  invalid hyperparameters and DataError for data a model cannot use
  ([`9592347`](https://github.com/sisinflab/warprec/commit/959234718d9312619d43f8dc048335439fc350e5))

- Serving a checkpoint that lacks what the policy or a context-aware model needs raises
  CheckpointError with the checkpoint's path
  ([`769fce3`](https://github.com/sisinflab/warprec/commit/769fce38590eb867f6e85a455402e356f5bb5724))

- The data layer raises DataError, DataNotFoundError, ConfigurationError and ExtensionError instead
  of ValueError and FileNotFoundError
  ([`f897d25`](https://github.com/sisinflab/warprec/commit/f897d25b54df548d33f391965150ff3f6c07fce4))

- The pipelines raise RunStateError for a resume that conflicts with the saved state, ClusterError
  for an unreachable Ray cluster, CheckpointError with its path for a load_from checkpoint that does
  not fit, and ConfigurationError or DataError for what they read
  ([`f1e8f72`](https://github.com/sisinflab/warprec/commit/f1e8f72f179f079a383d531e6e19e34a2902ca80))


## v2.1.9 (2026-10-13)

### Bug Fixes

- A custom module refused for its name no longer leaves its folder first on the import path, where
  it shadowed that module for processes started later
  ([`f892713`](https://github.com/sisinflab/warprec/commit/f892713e309b6db754105720a739c0720e082c4d))

- A paused and resumed trial draws the same shuffles, negatives and noise as an uninterrupted one,
  so it ends on the same weights and results
  ([`83e5f8a`](https://github.com/sisinflab/warprec/commit/83e5f8a209f0c6fa0f25014722b87e4c0056e5f8))

- After cross-validation the saved parameters give the epochs the model was retrained for, and a
  whole float hyperparameter stays a float
  ([`24819ae`](https://github.com/sisinflab/warprec/commit/24819ae6d19b1750f5ab3b2ec90a50e46a6445f0))

- CodeCarbon's process tracking measures the process a trial trains in, not the Ray Tune driver
  ([`188e903`](https://github.com/sisinflab/warprec/commit/188e90304827f56c422254d1f86607795d3e7b1a))

- In the swarm pipeline a custom callback's Ray Tune hooks reach the driver's callback, so what they
  collect is there at on_training_complete
  ([`6d783e4`](https://github.com/sisinflab/warprec/commit/6d783e49c9a6b0bf8d1121a6ea6f7b748c1b7277))

- Ray Tune trials no longer receive a copy of the custom and dashboard callbacks, which only the
  driver calls
  ([`73e8688`](https://github.com/sisinflab/warprec/commit/73e86885ccea07ff2fe82594cdf0a2d49a5cbaab))

- The cross-validation log lists the best hyperparameters without the internal iterations entry,
  which it gives separately
  ([`80ed77c`](https://github.com/sisinflab/warprec/commit/80ed77c0c6baa30d772b2279ca165a549cda5668))

- The estimate report gives a closed-form model's own space note instead of repeating the generic
  one next to it
  ([`fe14799`](https://github.com/sisinflab/warprec/commit/fe147995eeed6e84f5316e260b21f4ad25748db7))

- The estimate report gives a model's largest RAM peak, times closed-form models' evaluation, and
  measures at least one batch of a loader shorter than the warm-up
  ([`22c2b00`](https://github.com/sisinflab/warprec/commit/22c2b008754990f10ef1365fc479fd3f7e0488e0))

- The swarm pause message says the Ray Tune experiments resume from their last saved state
  ([`b697a31`](https://github.com/sisinflab/warprec/commit/b697a31340e34a27c32af5c4b05ebe6333699afc))

### Documentation

- Guides 10, 11 and 16 show exact resume, process-level CodeCarbon, the fuller estimate report,
  retrained epochs after cross-validation and where callback hooks run in swarm
  ([`5703409`](https://github.com/sisinflab/warprec/commit/57034097d9e46f8923129d809857e0ea6380324e))


## v2.1.8 (2026-10-13)

### Bug Fixes

- A custom metric that does not declare its blocks is evaluated alone like any other
  ([`05f1d14`](https://github.com/sisinflab/warprec/commit/05f1d1433fbde5f2120e3bcdd5e79bd86c0b9aee))

- A model's hyperparameters leave out class constants, so Pop and Random no longer report the base
  class's DATALOADER_TYPE
  ([`c148c3b`](https://github.com/sisinflab/warprec/commit/c148c3bcbb9f3d18eec4e285b6d48e8c35af98c6))

- A name already registered to another class, or a custom module name already taken, is refused
  instead of silently replaced
  ([`240c9df`](https://github.com/sisinflab/warprec/commit/240c9dffb496163a0c860c3d2fa7e3f673320e43))

- A parameter class extending a built-in one validates the fields it inherits, not only those it
  adds
  ([`4507ebd`](https://github.com/sisinflab/warprec/commit/4507ebd1305e3a4fefe7d3655e93a9b7ba42e967))

- A parameter class validates the model it is registered under, whatever the class is called
  ([`a8152de`](https://github.com/sisinflab/warprec/commit/a8152dea43f59506815d79f28d428d75a5f1525c))

- A stash entry named like an argument WarpRec passes to models or metrics is refused, naming the
  key
  ([`8ceaf66`](https://github.com/sisinflab/warprec/commit/8ceaf66725accab40cec437a693941b25e120bf9))

- Every global metric value is reported as a float and every user-averaged one as a per-user tensor
  ([`c050b67`](https://github.com/sisinflab/warprec/commit/c050b67517cdc106bfe1bfedaf836b2ced675ee4))

- ItemMADRating and UserMADRating evaluate models that score in float64, such as EASE
  ([`bb91ac5`](https://github.com/sisinflab/warprec/commit/bb91ac5abcd4ef6753ae827c3e91a3e93f785463))

### Documentation

- Guides 4 and 15 describe the refused stash keys and registry names, guides 9 and 14 show Pop's new
  checkpoint name and float coverage
  ([`820b2e6`](https://github.com/sisinflab/warprec/commit/820b2e65146268c94485dfd23d504d6434779527))

### Refactoring

- Remove the unused DATALOADER_TYPE model metadata and the DataLoaderType enum
  ([`129f9bf`](https://github.com/sisinflab/warprec/commit/129f9bfc096a4ef2a7bd04c93818869446c8f868))


## v2.1.7 (2026-10-12)

### Bug Fixes

- A clustering section reads a user or an item cluster file on its own, and one naming neither is
  refused at load
  ([`64c07b1`](https://github.com/sisinflab/warprec/commit/64c07b1fb4330910b62cec2807d088eef72081cb))

- A cold-start split requires its ratio, a cold-start validation split the test split would empty is
  refused, and a SplitSpec or split without its required parameters fails with a clear message
  ([`a862619`](https://github.com/sisinflab/warprec/commit/a8626193c0008dbe009fae578656592f81ff04bf))

- A context-aware model refuses side information that gives an item several rows, saying to give one
  row per item
  ([`597625d`](https://github.com/sisinflab/warprec/commit/597625dd777010041c39f9136a7253d6ab219caa))

- A design configuration giving a hyperparameter several values or a range is refused at load,
  naming the key
  ([`3abe673`](https://github.com/sisinflab/warprec/commit/3abe6738982b9525f735706c478317a2fb1c75d7))

- A filter given a key it does not take is refused at load, naming the key and listing the
  parameters it takes
  ([`e38d9e2`](https://github.com/sisinflab/warprec/commit/e38d9e292e7441f8e2913afdac69e022a9f99be1))

- A hyperparameter the model does not take is refused at load, naming it and listing the ones the
  model takes
  ([`a34b77a`](https://github.com/sisinflab/warprec/commit/a34b77a1f722f59c9afd6f49b71093149963a9e2))

- A null or out-of-range model or splitting seed is refused at load, as the evaluation seed already
  is
  ([`90af7e5`](https://github.com/sisinflab/warprec/commit/90af7e52033e43a06f55514c517b76741775f1bb))

- An unknown name in evaluation.metrics stops the run when the configuration loads and suggests the
  registered metric meant
  ([`eecf070`](https://github.com/sisinflab/warprec/commit/eecf070621196aca53c8ca7be4a6a8df33c21f7b))

- Azure Blob reading works for the dataset, the splits and every side input, and requires the blob
  name rather than a local path
  ([`91cf36a`](https://github.com/sisinflab/warprec/commit/91cf36a0becd946d14c6246e71bcf8ab1673f7fc))

- EucDistance and Hypervolume combine global sub-metrics such as ItemCoverage instead of failing on
  the first batch
  ([`c2e3100`](https://github.com/sisinflab/warprec/commit/c2e3100fea8ec33f322ee799693d85c163b9a503))

- EucDistance and Hypervolume reset their sub-metrics between evaluations and move them to the
  evaluation device
  ([`076df08`](https://github.com/sisinflab/warprec/commit/076df089f66ef2401d800f7e418e9620568c01c3))

- Loading a configuration that filters data read already split warns that the filters are ignored
  ([`2c99ce4`](https://github.com/sisinflab/warprec/commit/2c99ce4a4fd1162ddf93087a71fd172e8bc02390))

- PopREO, PopRSP, REO and RSP report NaN where they are undefined, and an empty popularity group no
  longer breaks the evaluation
  ([`bbd343d`](https://github.com/sisinflab/warprec/commit/bbd343d1e147da13c1cfc0751de0f914d3ca4c1d))

- The design, evaluation and estimate pipelines check at load that every model is registered and has
  the side information, context, knowledge graph and modalities it reads
  ([`6eabe5d`](https://github.com/sisinflab/warprec/commit/6eabe5d2a72e33283d694e751b072ff3aaa24e33))

### Documentation

- The guides show configurations refused at load and composite metrics reported per evaluation
  ([`effe3da`](https://github.com/sisinflab/warprec/commit/effe3da14bf21895a0a51b283ff473f12965f505))


## v2.1.6 (2026-10-12)

### Bug Fixes

- Context-aware models read each item's own attributes when the catalogue keeps unseen or held-out
  items
  ([`85a7896`](https://github.com/sisinflab/warprec/commit/85a7896eb624fa9cb8db97628ad0d2d74747716c))

- GSASRec's sliding windows keep every item of a history in which items repeat
  ([`45b7498`](https://github.com/sisinflab/warprec/commit/45b7498f2cd787535f1abab62a9f6cc4379ac1ff))

- LightSANs' position attention looks at each item and its past instead of the future
  ([`d813c3c`](https://github.com/sisinflab/warprec/commit/d813c3c187659dcfbc704aca5f10995756976004))

- Sampled evaluation grades positives by their rating on explicit data, as full evaluation does
  ([`c2fe8cc`](https://github.com/sisinflab/warprec/commit/c2fe8ccc100016d6a0e10973842d1269568cb08c))

- The first and last duplicate policies keep the earliest and latest row in file order on the polars
  backend too
  ([`d399da8`](https://github.com/sisinflab/warprec/commit/d399da833777a782df65a4644b7837f10a28bc4d))

### Documentation

- The guides read sampled batches with each positive's rating, and seed their loaders as the
  pipelines do
  ([`cb62c63`](https://github.com/sisinflab/warprec/commit/cb62c634e8e9475edb5bbd892406ec13bd0dc840))


## v2.1.5 (2026-10-12)

### Bug Fixes

- A null or out-of-range evaluation.seed is refused when the configuration is read
  ([`2596453`](https://github.com/sisinflab/warprec/commit/2596453a895e861003386b06189216ccb4cb96d1))

- Evaluation.seed decides the sampled candidates and the tie break, and trials reuse the sample
  prepared for them
  ([`522628f`](https://github.com/sisinflab/warprec/commit/522628f916cd7c8bfa3caca45542d58698a0f036))

- Random splits no longer reseed numpy's global random stream, and still produce the same splits
  ([`07c52b6`](https://github.com/sisinflab/warprec/commit/07c52b65b3d979785ba624d2d6d2e5cdaba8c995))

- The configured seed decides the shuffle order and negatives every iterative model trains on
  ([`e7af47f`](https://github.com/sisinflab/warprec/commit/e7af47fe35116ac64fdf7c187be6f02385678747))

- The eval pipeline builds each model with its configured seed instead of 42
  ([`60e22de`](https://github.com/sisinflab/warprec/commit/60e22de68dc238d70ff6bd09379568d2bb7be348))

- Ties in a ranking are broken for each user on their own, so a model that ties many items scores an
  average rather than one draw
  ([`864ce1f`](https://github.com/sisinflab/warprec/commit/864ce1f8d208f718aedf95872fe3b043fc85a08e))

- Written recommendations break ties as the evaluation does, so a run writes the lists it evaluated
  ([`b5f4e74`](https://github.com/sisinflab/warprec/commit/b5f4e749a3c999e1547b99439c91234fc94a0d82))

### Documentation

- The guides show ties broken for each user and evaluation.seed at work
  ([`9a42eea`](https://github.com/sisinflab/warprec/commit/9a42eeacbf2aee17641cbe608073852714d7b0de))

- Tie-breaking is described without claiming that torch.topk orders equal scores by position
  ([`e741ab2`](https://github.com/sisinflab/warprec/commit/e741ab2895ab03a481c11054c48cfd6ca7779761))

### Testing

- The tie-break test no longer expects torch.topk to return the lowest ids for equal scores, which
  it does not promise
  ([`ca0190d`](https://github.com/sisinflab/warprec/commit/ca0190d681cfe54891093be65ab6d4e0682e57d3))


## v2.1.4 (2026-10-09)

### Bug Fixes

- Significance tables follow Holm's step-down and Benjamini-Hochberg's step-up procedures, say
  Significant or Not significant, and flag the tests that ignore the pairing
  ([`cf8e624`](https://github.com/sisinflab/warprec/commit/cf8e624e83a009bcedd65e4e7c87bd1f04a43965))

### Documentation

- Configuration examples name the custom_modules key and the quick start counts 88 models
  ([`1ce2c05`](https://github.com/sisinflab/warprec/commit/1ce2c0536174e647225683a65cbae6936c062db7))

- Seventeen notebook guides walk through WarpRec on public datasets, replacing the sample scripts
  ([`472db8a`](https://github.com/sisinflab/warprec/commit/472db8aff23174c9321f8b063e8435e9a44d1280))

- The guides read significance tables as Significant or Not significant, and describe Holm's and
  Benjamini-Hochberg's procedures
  ([`49e78ad`](https://github.com/sisinflab/warprec/commit/49e78adaf9eef554239c16cf73fb587d927ec987))

- The how-tos for custom models, metrics, callbacks and recommendation files show code that runs
  ([`3fbb4a5`](https://github.com/sisinflab/warprec/commit/3fbb4a549f35f0fbec9abf1fa65906e4e9187f8e))

- The reference pages describe what the code does where they had said otherwise
  ([`479d103`](https://github.com/sisinflab/warprec/commit/479d103cec5a3bb692e2007e0a92d8363ec6e808))


## v2.1.3 (2026-10-08)

### Bug Fixes

- A run whose saved state is discarded sets the old Ray Tune experiment aside instead of restoring
  it, and a changed model is optimized again even if it had completed
  ([`bbd01a7`](https://github.com/sisinflab/warprec/commit/bbd01a76579e9e598deab70bf85dc526e65e5237))

- A server with no ray_address starts a Ray instance of its own instead of joining, and on stopping
  shutting down, one already running
  ([`fc4f465`](https://github.com/sisinflab/warprec/commit/fc4f465aca11a56930e7656fdd1268319c032651))

- Context-aware models evaluate, full and sampled, with a multi-valued context field
  ([`9511afb`](https://github.com/sisinflab/warprec/commit/9511afb7c900abd438361ba1254486fc24e9e422))

- Context-aware models train with numeric context fields, and pool every value of a multi-valued
  field into its bias
  ([`ea43ce1`](https://github.com/sisinflab/warprec/commit/ea43ce10dd9546d6ddac81644548bb4c4432e99e))

- Early stopping with monitor: loss stops a trial when the epoch's mean training loss stops falling
  ([`51ad56f`](https://github.com/sisinflab/warprec/commit/51ad56f733d72e04a2d87bcc18d651a2cfd10124))

- Explanations count co-occurrences above 127 correctly
  ([`fa72810`](https://github.com/sisinflab/warprec/commit/fa72810e651221430070cbcac102ff6a4f86860d))

- ReduceLROnPlateau trains instead of failing at the first step, stepping on the epoch's mean
  training loss
  ([`e237582`](https://github.com/sisinflab/warprec/commit/e237582f0f4b53e74069292a4f03df21156a182d))

- Reusing an evaluator gives every evaluation the same tie break and sampled permutation, so a
  result no longer depends on what was evaluated before
  ([`93c8773`](https://github.com/sisinflab/warprec/commit/93c877381d59ca783c8aade4ede13cc5cb3083cd))

- Sampled evaluation draws its negatives uniformly, or by popularity, instead of favouring low item
  indices
  ([`40fd552`](https://github.com/sisinflab/warprec/commit/40fd552becea77f2dc8aec87ad82d2bea537375d))

- Sequential models score batches whose histories are shorter than max_seq_len or empty, as under
  user cold start
  ([`4868227`](https://github.com/sisinflab/warprec/commit/4868227f1c53d8039147e7709db96ee7fcd40f02))

- The design, eval and estimate pipelines no longer start a local Ray instance to size their
  DataLoader
  ([`2b897d5`](https://github.com/sisinflab/warprec/commit/2b897d548193f4c53c5145b466210a176600ffc1))

- The estimate pipeline times full evaluation of iterative models and masks seen items as the
  evaluator does
  ([`5c57642`](https://github.com/sisinflab/warprec/commit/5c576429cac1ac785afeb558b24584910da9f1a2))

- The eval pipeline restores closed-form models from meta.load_from instead of refitting them, and
  stops on a missing checkpoint or one trained on other ids
  ([`2daa42b`](https://github.com/sisinflab/warprec/commit/2daa42b57adb4e42593842166cfa9325db0ba518))

- The MLflow dashboard logs metrics as <metric>/<k>, which MLflow accepts, instead of failing on the
  first report
  ([`1063ed8`](https://github.com/sisinflab/warprec/commit/1063ed88a950927982cd048b8c6b5b16eaaf9f05))

- The model retrained after cross-validation trains for the epochs desired_training_it settled on,
  not for the full epochs
  ([`b22fe75`](https://github.com/sisinflab/warprec/commit/b22fe75c2b83b13235e10e6a819c5a55229882b2))

- The swarm pipeline writes the same results, parameters, saved models and time report as the train
  pipeline, and compares every model it evaluated
  ([`5a991d9`](https://github.com/sisinflab/warprec/commit/5a991d9c854093ba81ccb413d5d817caabf972c0))

- The time report gives inference time in milliseconds and average trial time in seconds, as their
  column names say
  ([`7aa76fd`](https://github.com/sisinflab/warprec/commit/7aa76fde56fbe5715352aeafbad78f4c75ce35d9))

- Train-pipeline trials train with the configured precision and gradient clipping
  ([`151c70b`](https://github.com/sisinflab/warprec/commit/151c70b2e410f9cde024e26fc2c17f4fdfd9e7f6))


## v2.1.2 (2026-10-07)

### Bug Fixes

- The train and swarm pipelines start from any directory, not only from inside the WarpRec
  repository
  ([`8b04558`](https://github.com/sisinflab/warprec/commit/8b045580068794d3ad8692f62293842933644c0f))


## v2.1.1 (2026-10-07)

### Bug Fixes

- Custom metrics can be configured with parameters under complex_metrics
  ([`42e7cb5`](https://github.com/sisinflab/warprec/commit/42e7cb56350947ac20fe436e9b9719c81a87db64))

- Custom modules given as a path are imported, on the driver and on every Ray worker
  ([`d875e80`](https://github.com/sisinflab/warprec/commit/d875e806cdd80aa2acc146d2db507289e546a980))

- Every validation set is aligned with the train set it validates
  ([`1d97b11`](https://github.com/sisinflab/warprec/commit/1d97b114695bcf076029fe803fef81b0f62e44cf))

- Pre-split cross-validation folds can be loaded, each aligned with its own train set
  ([`ac3059d`](https://github.com/sisinflab/warprec/commit/ac3059d3be0824fe570d59a6e1f35ff31e632252))

- Sequential histories stay with their users when the last users have no training interactions
  ([`4203ef6`](https://github.com/sisinflab/warprec/commit/4203ef6013460b6d6d23b02023ff046115b37ac9))

- User and item cluster files can be read
  ([`45d9edc`](https://github.com/sisinflab/warprec/commit/45d9edc5bee5b7ba112f33240026ba8932b025e5))


## v2.1.0 (2026-10-07)

### Bug Fixes

- BPR contrasts each positive with its own negative instead of every negative in the batch
  ([`a85bb12`](https://github.com/sisinflab/warprec/commit/a85bb126312a3321376040062c8ff645b8a1d0ce))

### Documentation

- Documented the KaHFM and KGFlex knowledge models
  ([`bd4e9ce`](https://github.com/sisinflab/warprec/commit/bd4e9ce4736ebfdd7094c92f4f439d528a55b56f))

- KGFlex says how it behaves on a sparse knowledge graph
  ([`1449d79`](https://github.com/sisinflab/warprec/commit/1449d7996fa80dfeeec1925772525f3aab627405))

### Features

- A knowledge graph can describe its items as first- and second-order features
  ([`acf8067`](https://github.com/sisinflab/warprec/commit/acf80671ba491b85d0240ddb2979e04b70dc8c5e))

- Added the KaHFM knowledge model, whose factors are the features of the graph
  ([`419d4be`](https://github.com/sisinflab/warprec/commit/419d4bea5b0ab84d05b5bc5e0b2d857bf86446c4))

- Added the KGFlex knowledge model, which factorizes the features each user is expert about
  ([`0ae377f`](https://github.com/sisinflab/warprec/commit/0ae377fd95d3a511e52f4a1a3ac91d95e63b9a56))

- KGFlex comes back from a checkpoint with the features it was trained on
  ([`3d7ab4f`](https://github.com/sisinflab/warprec/commit/3d7ab4f4de7e98d3a9a6d90b6c5b2c6310b7c847))

- KGFlex does not walk the graph for features no user may keep
  ([`cd06151`](https://github.com/sisinflab/warprec/commit/cd06151e2c71d4572262d2f1056ee74b4d4e0e8f))


## v2.0.0 (2026-10-06)

### Bug Fixes

- Graph models no longer repeat PyTorch Geometric's internal warnings in every process
  ([`296a2f9`](https://github.com/sisinflab/warprec/commit/296a2f920986f287bc65f66c8252417391365e99))

### Build System

- Building from source requires poetry-core 2, which reads the project table
  ([`517fbd8`](https://github.com/sisinflab/warprec/commit/517fbd8f3ba662e8c63d2098f159f5eb726ca80f))

### Chores

- The serving configuration passes the package-wide type check
  ([`b33f86b`](https://github.com/sisinflab/warprec/commit/b33f86b9f994ddac504cff328144cc7ab464e4a0))

- The training facts the pipeline saves pass the package-wide type check
  ([`dcc092d`](https://github.com/sisinflab/warprec/commit/dcc092d6fb25f5234bb52b7e6619a33d8a652934))

### Continuous Integration

- Pydoclint runs in an environment of its own, so the mcp extra is installed and tested
  ([`1a35cb6`](https://github.com/sisinflab/warprec/commit/1a35cb605fae6d847c4214d60341e2ab5dc21034))

### Documentation

- Served models can be deployed on one machine, Docker, Kubernetes, Ray clusters and KubeRay
  ([`edc6586`](https://github.com/sisinflab/warprec/commit/edc65869793ed2d25314082398d7b70c31d6ef19))

- Serving trained models is documented end to end
  ([`8d4da39`](https://github.com/sisinflab/warprec/commit/8d4da39242b9d02cf2cdcb7a9cd15705e56dc4c8))

- The serving guide covers model cards, the catalogue, context, filters, explanations and the MCP
  surface
  ([`98524b4`](https://github.com/sisinflab/warprec/commit/98524b40c62a59f7412dfd46a3d4cd1b15b83d13))

- The serving guide lists the extras graph models need and the dashboard serve deploy uses
  ([`dfbaa64`](https://github.com/sisinflab/warprec/commit/dfbaa644f451271d449e3f4f420f73df01a8478f))

### Features

- A saved checkpoint restores every model without the training data
  ([`a43fdfd`](https://github.com/sisinflab/warprec/commit/a43fdfdf21501c7ded12bc6fb3a6a88be90d521a))

- A saved model answers batched recommendation requests
  ([`632e300`](https://github.com/sisinflab/warprec/commit/632e300fbf6cf0122f5e462f52ed4fb1400b2500))

- A saved model carries the seen items and histories serving needs
  ([`33f3e2a`](https://github.com/sisinflab/warprec/commit/33f3e2a691f98a6b64b87d9687791dbf10591f21))

- A saved model records its test metrics as the averages the results table reports
  ([`063aa90`](https://github.com/sisinflab/warprec/commit/063aa9071655572dc38ca1285f97f7aee12d1fa7))

- A saved model records what it was trained on, how it scored and the context it saw
  ([`bacffcc`](https://github.com/sisinflab/warprec/commit/bacffcc0dcde07a2a96323da507e3519f426f145))

- A serving endpoint can describe itself, name its items and the attributes they carry
  ([`154fe8e`](https://github.com/sisinflab/warprec/commit/154fe8ea0606cbbb7ca109429700c7293262e4c8))

- An empty multi-valued context is served as padding, as in training
  ([`d6f33b3`](https://github.com/sisinflab/warprec/commit/d6f33b30f996e6512f1552442d11d05458408716))

- An exported serving application listens on every interface unless a host is set
  ([`cbe2998`](https://github.com/sisinflab/warprec/commit/cbe2998e1f17f47fd25310017da77addb4f8f903))

- Concurrent score requests to a served model share one forward pass
  ([`56dd579`](https://github.com/sisinflab/warprec/commit/56dd579c51e01c1926669dd28b0259fd4bfe45a8))

- Context-aware models are served with the context each request describes
  ([`bc00ca5`](https://github.com/sisinflab/warprec/commit/bc00ca50ed206cf5770cd5b3d78fe7e3fe84adf9))

- Each served model has a card that says how to ask it, what it knows and how it was trained
  ([`b7e89ac`](https://github.com/sisinflab/warprec/commit/b7e89acbe4352173fbf8db3de2f1cdcbfcfb1bef))

- Each serving replica accepts enough concurrent requests to fill a batch
  ([`75bb246`](https://github.com/sisinflab/warprec/commit/75bb246f1b9043f3ffaade2f0c8e592c31681205))

- MCP clients are told what the server does and get tools, resources and prompts for every model
  ([`564ebac`](https://github.com/sisinflab/warprec/commit/564ebac0e646b604c1c608bc0ef32849ac263c66))

- Models that score on the CPU are served there instead of reserving a GPU
  ([`b32bc98`](https://github.com/sisinflab/warprec/commit/b32bc98b66503828e2fd43ad3763796770876958))

- Saved models are served over HTTP with Ray Serve, now an optional extra
  ([`b43ae94`](https://github.com/sisinflab/warprec/commit/b43ae941bf3b59eb54a88ec522923cab22f3af80))

- Sequential models declare whether they need a known user to score a session
  ([`6862a6d`](https://github.com/sisinflab/warprec/commit/6862a6dddafccc5aa787c58867937ef9a97b8368))

- Served items can be searched and looked up by name, with suggestions for near misses
  ([`8113521`](https://github.com/sisinflab/warprec/commit/81135211bdadbcc703ccdc1815ce92edc80267c8))

- Served items carry a name only when an item catalogue is configured
  ([`292885d`](https://github.com/sisinflab/warprec/commit/292885d6ce5b02bb608e970a16c5723a2670e5ae))

- Served models are exposed to agents over MCP
  ([`93950ec`](https://github.com/sisinflab/warprec/commit/93950ec9eb6545bcf6f0f990a36a2e8e9874bb36))

- Served models filter by item attributes, list popular items and explain with training evidence
  ([`ce78dc9`](https://github.com/sisinflab/warprec/commit/ce78dc9749fec996a7f1382e41b785cf47aaeca3))

- Served models score candidates and resolve item names
  ([`ce093a1`](https://github.com/sisinflab/warprec/commit/ce093a1687f96b2c76cb76946934464b8f1ce6d3))

- Stopping the warprec.serve command on a shared Ray cluster removes only its own application
  ([`45b1353`](https://github.com/sisinflab/warprec/commit/45b1353e849de3d8bc16ae2af879d652201b3528))

- The REST API serves model cards, context, item search, lookups, popular items, filters and
  explanations
  ([`25eb295`](https://github.com/sisinflab/warprec/commit/25eb295d9f991a44e5d2a341a580bfdb4c9c30a9))

- The serving configuration is validated and documented
  ([`d2b31bf`](https://github.com/sisinflab/warprec/commit/d2b31bffa8d6fd2f2688d9438718eea9c81927a0))

- The serving configuration refuses numbered CUDA devices and gives replicas absolute paths
  ([`11d9124`](https://github.com/sisinflab/warprec/commit/11d9124a61a0415e9994c8f9815e45f1ba5f32ba))

- The serving gateway reserves no CPU and only the health route skips the API key
  ([`36f91f2`](https://github.com/sisinflab/warprec/commit/36f91f2ec5bdf867f77ebc1f5680a3062ec87a69))

- The warprec.serve command refuses MCP up front when fastmcp is missing
  ([`7a32b34`](https://github.com/sisinflab/warprec/commit/7a32b34cf0b04c0afa822ab1fb7525cd3c80f42a))

- The warprec.serve command starts the serving application or exports it for a cluster
  ([`0ef0a8d`](https://github.com/sisinflab/warprec/commit/0ef0a8dba7dd23b0d66cedc2fe6480e28f4aa037))

- Users without a training history are served as unknown users
  ([`e6fdc23`](https://github.com/sisinflab/warprec/commit/e6fdc23e58d79b661d30ecd8d9cab5bc9b776996))

### Refactoring

- The standalone REST and MCP servers are removed in favour of warprec.serve
  ([`acb71d4`](https://github.com/sisinflab/warprec/commit/acb71d43a564619225d677c809b378a500707c4f))

### Testing

- The score batching probe runs in its own process instead of leaking a queue into the deployment
  ([`5f34c9b`](https://github.com/sisinflab/warprec/commit/5f34c9b50dc09e17013a655c36a509b6c6b3f699))

### Breaking Changes

- Ray Serve is no longer installed with warprec. Install the serving extra, pip install
  "warprec[serving]", to serve models, or "warprec[mcp]" for the MCP endpoint.

- The serving/ directory, its serving_config.yml and the /api/warprec/v1 routes are gone. Serve
  models with python -m warprec.serve -c serve.yml and the /v1/models routes.


## v1.15.2 (2026-09-29)

### Bug Fixes

- Ensure generator device compatibility
  ([`5138ef0`](https://github.com/sisinflab/warprec/commit/5138ef029576ee25554a4a480d0c307a507eb9e6))


## v1.15.1 (2026-09-28)

### Bug Fixes

- The popularity sampling exponent is configurable instead of hard-coded
  ([`efba294`](https://github.com/sisinflab/warprec/commit/efba294a20d1e980c5c9f677eb3c71bad72fc502))

### Continuous Integration

- The coverage floor leaves headroom instead of tracking the suite
  ([`aaaf54d`](https://github.com/sisinflab/warprec/commit/aaaf54dea8e0535bb33b5cfbc7c6f8bc41f10420))

### Documentation

- The popularity sampling exponent is documented
  ([`f122515`](https://github.com/sisinflab/warprec/commit/f122515515fb9996d42b1a0c4231d4958325ee60))

### Refactoring

- Interactions drops the context state it no longer reads
  ([`8709c2d`](https://github.com/sisinflab/warprec/commit/8709c2dca031517f0480174ad7e07dab3a0da06b))

### Testing

- The popularity sampling exponent is checked to move the draw
  ([`65f2a85`](https://github.com/sisinflab/warprec/commit/65f2a85b22e4a5e8d279fe732d2255fc6a0d4d4c))


## v1.15.0 (2026-09-28)

### Bug Fixes

- BiasDisparityBS measures the training data it is named after
  ([`b4f3cfe`](https://github.com/sisinflab/warprec/commit/b4f3cfefa4c8ebbdeee43fabaeab648a9b84a870))

- The interaction matrix refuses contexts instead of misaligning them
  ([`8b8fbf7`](https://github.com/sisinflab/warprec/commit/8b8fbf75a75152540f8382967ca2fec6f1117e68))

### Continuous Integration

- The dependency install is retried when the package index fails
  ([`7516bb9`](https://github.com/sisinflab/warprec/commit/7516bb9e1626819d3ccf3dc0a454b4a3eb8f7c60))

### Documentation

- BiasDisparityBS is described as the bias source, not a score
  ([`f1cef9c`](https://github.com/sisinflab/warprec/commit/f1cef9ca81f0fef28544e6b2cf7c539a6a1e2b34))

- Contextual training states that it needs the reader context section
  ([`1fc8671`](https://github.com/sisinflab/warprec/commit/1fc86714e1b4c7b92bb0a7b540287c04a35e67ed))

- LogLoss is documented and the metric count is updated
  ([`aa11a69`](https://github.com/sisinflab/warprec/commit/aa11a69a31a3b8c4309a7a9ad0f784be225424b2))

- The sampled evaluation negative sampling keyword is documented
  ([`51ee70c`](https://github.com/sisinflab/warprec/commit/51ee70cd6ed43a3130615f092ebf26522f54816b))

### Features

- LogLoss measures how calibrated a model's scores are
  ([`c7e1e2b`](https://github.com/sisinflab/warprec/commit/c7e1e2bb822b0af955c085ec9187c578f58c96c4))

- Sampled evaluation can draw its negatives by popularity
  ([`e1e55f8`](https://github.com/sisinflab/warprec/commit/e1e55f8adad86b180f7254526bc114b9cecbc97c))

### Testing

- LogLoss is pinned against a hand-computed cross-entropy
  ([`43cad5a`](https://github.com/sisinflab/warprec/commit/43cad5ae344cb6112bda57904e6ab28330f7d070))

- Popularity-sampled evaluation is checked to draw harder negatives
  ([`f985761`](https://github.com/sisinflab/warprec/commit/f985761a23f99992088498a848de50d0a9caea6c))

- The BiasDisparity metrics are pinned against hand-computed bias
  ([`8c0647a`](https://github.com/sisinflab/warprec/commit/8c0647a553bac4c5722c46fc1b7a1446e125d6ee))

- The two pointwise datasets are pinned where they agree and where they differ
  ([`ef99296`](https://github.com/sisinflab/warprec/commit/ef992963743a36f52bf835603643bca97d64cadd))


## v1.14.2 (2026-09-25)

### Bug Fixes

- A user with no history is scored instead of crashing or returning NaN
  ([`624101f`](https://github.com/sisinflab/warprec/commit/624101f06a06f2d53818ddb513b8a188f709e00f))

### Documentation

- The cold start guide states what an empty history is scored from
  ([`2565b6a`](https://github.com/sisinflab/warprec/commit/2565b6a8a0df0183d225407fe90ac086caca89d7))

### Testing

- A user with no history is checked against every sequential model
  ([`53b1234`](https://github.com/sisinflab/warprec/commit/53b12341e1dfa53c270dee6794ca4d6b0f372581))


## v1.14.1 (2026-09-25)

### Bug Fixes

- PopREO counts only the relevant recommendations
  ([`d87d162`](https://github.com/sisinflab/warprec/commit/d87d162736d2f78377847254a417322bd65ef3b8))

- PopRSP divides by what was actually on offer
  ([`84299cc`](https://github.com/sisinflab/warprec/commit/84299cc64e89addc3143edb74802730cf3d9e456))

- RSP counts the available items instead of estimating them
  ([`040ca63`](https://github.com/sisinflab/warprec/commit/040ca639506aa5a4fae93ce8b9ac4c2cef3021f9))

### Continuous Integration

- A published release can be uploaded again
  ([`3aee52f`](https://github.com/sisinflab/warprec/commit/3aee52fad82224ebbc38e7bb22b9fb3d8e578ed6))

### Testing

- PopREO is pinned on a fixture that separates the two readings
  ([`f06b45a`](https://github.com/sisinflab/warprec/commit/f06b45aa47d7061ae8422e350a8fdfe1e9299c37))

- The parity metrics are pinned against hand-computed rates
  ([`b6f361a`](https://github.com/sisinflab/warprec/commit/b6f361a9f1d104c9da7ad16776d5031aec788878))


## v1.14.0 (2026-09-25)

### Documentation

- Documented precision and gradient clipping
  ([`4d98876`](https://github.com/sisinflab/warprec/commit/4d98876a47eb2fe61d336450d960c780368f12f2))

- Named the models that cannot use mixed precision
  ([`25fb2a8`](https://github.com/sisinflab/warprec/commit/25fb2a887f9bd19903885bd21888b558f3c47d94))

- Say where mixed precision is worth setting
  ([`3e860ba`](https://github.com/sisinflab/warprec/commit/3e860baa36d0b387505afd4bd9928efa5d1cb6a3))

- Warn about families rather than listing every model
  ([`7415eac`](https://github.com/sisinflab/warprec/commit/7415eacf493d0bc5963bb757e60a192aab01728a))

### Features

- Mixed precision and gradient clipping are configurable
  ([`eb518f0`](https://github.com/sisinflab/warprec/commit/eb518f032ec3838ed0c615479853de112ecf0d2c))

### Refactoring

- One place decides how a trainer is built
  ([`1c5bfb2`](https://github.com/sisinflab/warprec/commit/1c5bfb28ccc7ca0689a92bf1e093ff49b9f68b1c))

### Testing

- The trainer runtime settings are covered
  ([`c6d1644`](https://github.com/sisinflab/warprec/commit/c6d164467f8701dfabe1164bd218f38e127a0e9a))


## v1.13.1 (2026-09-24)

### Bug Fixes

- F1 leaves out the users it cannot score
  ([`3da4842`](https://github.com/sisinflab/warprec/commit/3da48423958d3d6a6314d79b78b675ad79697a2d))

- GAUC asks for the block its update needs
  ([`23154e4`](https://github.com/sisinflab/warprec/commit/23154e422a9d30dc6d4716b5222bcee255061b87))

- Negative sampling draws from the whole catalogue
  ([`857282a`](https://github.com/sisinflab/warprec/commit/857282a1afad29d10fc7899fa4aadfcb8457e1f5))

- Sampled evaluation refuses an impossible request instead of hanging
  ([`7901d35`](https://github.com/sisinflab/warprec/commit/7901d35d430299b69637f82df4f7c14d7782ff90))

- SNIPS normalises over the candidates it was given
  ([`7f3a2fb`](https://github.com/sisinflab/warprec/commit/7f3a2fbabc8b2f53ee8d08f8421a9a4774f9abb6))

- The clustered and feature metrics no longer trip on the padding row
  ([`0e96cd7`](https://github.com/sisinflab/warprec/commit/0e96cd75c28893a8a3ba934cc14840ea6944e5a8))

### Continuous Integration

- Raise the coverage floor to 76 percent
  ([`89d2b07`](https://github.com/sisinflab/warprec/commit/89d2b07788953ad34969f646a0f57307d11cb961))

- Raise the coverage floor to 80 percent
  ([`af0a1fd`](https://github.com/sisinflab/warprec/commit/af0a1fd21a5194829bdbfef53f05dd892a2d9ba7))

### Testing

- A cold-start split keeps every training item drawable
  ([`3bdba3b`](https://github.com/sisinflab/warprec/commit/3bdba3bb36e89119546269e439d357f9268f6ae1))

- Metrics are pinned against hand-computed values and smoke-tested
  ([`f6aa63f`](https://github.com/sisinflab/warprec/commit/f6aa63fdab3d562b886fd894e0bcd65785297a19))

- The context array and the cloze collation are covered
  ([`8982b43`](https://github.com/sisinflab/warprec/commit/8982b439a205f6a9459e6c672f2d64f520bc7166))

- The tie-break test no longer assumes a platform's topk ordering
  ([`26544f6`](https://github.com/sisinflab/warprec/commit/26544f64a18c20168b03452f866d54a82d0b554c))


## v1.13.0 (2026-09-24)

### Bug Fixes

- A model's optional hyperparameters can be left out
  ([`b3ae21f`](https://github.com/sisinflab/warprec/commit/b3ae21f76c4e10a16abcb8248c738b1189416106))

- The interaction dataloader draws from its own generator
  ([`1c8f9ef`](https://github.com/sisinflab/warprec/commit/1c8f9ef6231d9ab3fa9826ec220c468365693462))

### Continuous Integration

- Coverage is enforced at a floor
  ([`b490053`](https://github.com/sisinflab/warprec/commit/b4900531db27fb92c0ef6f01bee92ffafef8519c))

### Documentation

- Documented DiffRec
  ([`17edc48`](https://github.com/sisinflab/warprec/commit/17edc48101ab789a119a55085462d5a215b9da85))

### Features

- Added the DiffRec diffusion model
  ([`f005c25`](https://github.com/sisinflab/warprec/commit/f005c25bc764766319f31cdf348f341e12f4e8e8))

### Performance Improvements

- KGCN shares its walk over the graph across users
  ([`6ef109e`](https://github.com/sisinflab/warprec/commit/6ef109e7b7adf7cb1ddacc33b00edaccae0d5fb5))

### Refactoring

- Interactions maps to index space through the shared helper
  ([`3c89e3c`](https://github.com/sisinflab/warprec/commit/3c89e3ca42f45aefc700b85126ecea5b34d519a6))

- Sessions works out its valid targets in one place
  ([`d90d86d`](https://github.com/sisinflab/warprec/commit/d90d86dfab679e2d73ab095ca0e3d700a9679ac2))

### Testing

- DiffRec, the interaction loader and optional defaults
  ([`0225d11`](https://github.com/sisinflab/warprec/commit/0225d112ee04f6fac32aaf26ba31eeb7cc521cea))


## v1.12.0 (2026-09-24)

### Bug Fixes

- Warn when a knowledge graph covers little of the catalogue
  ([`a6264bd`](https://github.com/sisinflab/warprec/commit/a6264bddb74925139f2341710a1ebf63be6f5cae))

### Documentation

- Documented the seven new knowledge and multimodal models
  ([`45ff26f`](https://github.com/sisinflab/warprec/commit/45ff26fdd41f7e7be2ec54f0de65de512593cf5a))

### Features

- Added the KGCN, KGIN and RippleNet knowledge models
  ([`b7ce3ed`](https://github.com/sisinflab/warprec/commit/b7ce3ed89fd3985beb6331f47ee6a2f293d3d4e4))

- Added the MMGCN, LATTICE, MGCN and BM3 multimodal models
  ([`2d99100`](https://github.com/sisinflab/warprec/commit/2d99100b0456e7f9e14297c5222ae2ef53546206))

- The knowledge graph exposes entity neighbourhoods
  ([`8b5d3a4`](https://github.com/sisinflab/warprec/commit/8b5d3a478da8f7f16f3e5123d3e2388e68328ef5))

### Refactoring

- The feature neighbour graph moved to the multimodal mixin
  ([`4ad4c94`](https://github.com/sisinflab/warprec/commit/4ad4c9479e2ef70736419619412cb7d15c34dfde))

### Testing

- The new knowledge and multimodal models are tested behaviourally
  ([`cf0cb8f`](https://github.com/sisinflab/warprec/commit/cf0cb8fa2428035c132f8d6e639d197f925fa96a))


## v1.11.0 (2026-09-23)

### Bug Fixes

- A model's name no longer changes with its buffers
  ([`6cdf85a`](https://github.com/sisinflab/warprec/commit/6cdf85a99edd0937e051a89420e73f4b3f05f519))

### Documentation

- Documented the multimodal family and its configuration
  ([`30b19d0`](https://github.com/sisinflab/warprec/commit/30b19d0f5f719b8c5aa8e3999a955f16bee28609))

### Features

- Added multimodal item features to the data layer
  ([`449d122`](https://github.com/sisinflab/warprec/commit/449d1223f3b47957ccc124c0fb6f309de702ee52))

- Added the VBPR and FREEDOM multimodal models
  ([`b12321f`](https://github.com/sisinflab/warprec/commit/b12321fdd629dd030f70f1b42bec0d24473c19df))

### Testing

- The multimodal layer and its models are tested behaviourally
  ([`68c96ca`](https://github.com/sisinflab/warprec/commit/68c96ca62f5a90068a23f57ac8a3f43743ede861))

- The shared fixture carries multimodal features
  ([`a8913bc`](https://github.com/sisinflab/warprec/commit/a8913bc5e94243b1f09504a6d60c34add363405e))


## v1.10.0 (2026-09-23)

### Documentation

- Documented the knowledge-aware family and its configuration
  ([`1d3546f`](https://github.com/sisinflab/warprec/commit/1d3546f644344a4811e0e6c1d1c8de6799db7589))

### Features

- Added a knowledge graph to the data layer
  ([`8cf9521`](https://github.com/sisinflab/warprec/commit/8cf95215c23cc9b81ebe95a2bb0b8638cdf5db4c))

- Added the CKE and KGAT knowledge-aware models
  ([`0b3b2a5`](https://github.com/sisinflab/warprec/commit/0b3b2a5a203ccbdb6057295f1c04f1eebc9697dd))

### Testing

- The knowledge graph and its models are tested behaviourally
  ([`33d6e14`](https://github.com/sisinflab/warprec/commit/33d6e1494aa4275f7669651e96e8850824f8580a))

- The shared fixture carries a knowledge graph
  ([`23ad1dc`](https://github.com/sisinflab/warprec/commit/23ad1dc52941a78df03c0e643d41b9eb79ecea74))


## v1.9.0 (2026-09-22)

### Bug Fixes

- MultiVAE estimates from the posterior mean instead of a single draw
  ([`f91aa70`](https://github.com/sisinflab/warprec/commit/f91aa708640d531845743eec017193fab9b0af63))

- The Random baseline draws from its own seed
  ([`8213975`](https://github.com/sisinflab/warprec/commit/82139753d0d44576cdf6e6dfc95ffd1c38dfdf98))

### Documentation

- Documented the TwoTower model
  ([`c9419f9`](https://github.com/sisinflab/warprec/commit/c9419f93dff9abcd174500b691447dcfd04bc899))

### Features

- Added the TwoTower retrieval model trained with in-batch negatives
  ([`0fda24f`](https://github.com/sisinflab/warprec/commit/0fda24f29b21dc7dfdff148bc48e61f0008a141b))

### Testing

- The smoke suite checks the sampled path against the full ranking
  ([`bcb0a0a`](https://github.com/sisinflab/warprec/commit/bcb0a0a5ba2127d52bc03a31ea7faa2617abdae1))


## v1.8.1 (2026-09-22)

### Bug Fixes

- Writing recommendations for a context-aware model refuses instead of crashing
  ([`6817ced`](https://github.com/sisinflab/warprec/commit/6817ced60d402b382be65d3f0f73934e7f377d71))

- Written recommendations follow the configured seen-item rule
  ([`fd0273c`](https://github.com/sisinflab/warprec/commit/fd0273c1b65c72dbefb3d5db211ed8ba89948947))

### Documentation

- Noted that context-aware models cannot write recommendations
  ([`0e6e284`](https://github.com/sisinflab/warprec/commit/0e6e284f2bf31bc35d70da71bd26ef4f7bffcabb))

- Noted that mask_seen governs the written recommendations too
  ([`13da45b`](https://github.com/sisinflab/warprec/commit/13da45b6f91168b8563662d6ca21e098d4636074))

### Testing

- Added regression tests for the contextual recommendation refusal
  ([`538b6f5`](https://github.com/sisinflab/warprec/commit/538b6f5c8942b25db6dea847ae29517a9f734766))

- Added regression tests for the seen-item rule of written recommendations
  ([`0812901`](https://github.com/sisinflab/warprec/commit/0812901d8bdcd072ee6f769cd29e73654d8a2538))


## v1.8.0 (2026-09-22)

### Bug Fixes

- Cold-start protocols keep the entities they hold out of training
  ([`7116560`](https://github.com/sisinflab/warprec/commit/711656051594a29947dc0214ec2edacb4639fa22))

- Ties in the ranking are broken at random instead of by item id
  ([`7d030aa`](https://github.com/sisinflab/warprec/commit/7d030aa6ce247b7443eb522f13fe53b42c5e455f))

### Documentation

- Documented how to read a restricted candidate pool
  ([`3134519`](https://github.com/sisinflab/warprec/commit/313451938e0a4b05eeb2e89facb5e6a62c52eb7b))

- Documented re-ranking
  ([`9821802`](https://github.com/sisinflab/warprec/commit/98218026a05154b91fd7ef49a5584f49fbdce967))

- Documented the cold-start protocols and the candidate restriction
  ([`1c82dad`](https://github.com/sisinflab/warprec/commit/1c82dadff19ccf8a754db65f8a25bf763691094a))

- Documented the propensity model and the debiased estimators
  ([`4341f5d`](https://github.com/sisinflab/warprec/commit/4341f5d94d96032757a4257ad149dec5bf5ade46))

- Refreshed the strategy counts and the capability summaries
  ([`cb1a101`](https://github.com/sisinflab/warprec/commit/cb1a1016a7ece8a57038c7f00983e403c2e0310d))

### Features

- Added a candidate restriction so cold-start runs measure cold items
  ([`6c9641f`](https://github.com/sisinflab/warprec/commit/6c9641f384eb8b61dcbd49a4c19cb77fe10061ae))

- Added inverse propensity estimators that correct evaluation for exposure bias
  ([`bae884f`](https://github.com/sisinflab/warprec/commit/bae884fb906c3b45a933c85c4c8869a2687f3037))

- Added item and user cold-start splitting strategies
  ([`ae489a1`](https://github.com/sisinflab/warprec/commit/ae489a1d0286b7569745027c7bd485eaf0164f40))

- Added MMR and calibration re-ranking applied to evaluation and written recommendations
  ([`4aaf60a`](https://github.com/sisinflab/warprec/commit/4aaf60a4bae9520476caad434b61e4405e01a0df))

### Performance Improvements

- The ranking tie break only shuffles the rows that are actually tied
  ([`66ba80b`](https://github.com/sisinflab/warprec/commit/66ba80b4290c6c952fa9daff31b7054f1facc87f))

### Refactoring

- Shared the seen-item masking between evaluation and recommendation writing
  ([`f6bee42`](https://github.com/sisinflab/warprec/commit/f6bee42c8038579be9b2716a4e7e3bf0c18ddbf1))

### Testing

- Added behavioural tests for debiased evaluation, cold-start and re-ranking
  ([`cab3dca`](https://github.com/sisinflab/warprec/commit/cab3dca38a8b227a5efab793c0bae79586166b20))


## v1.7.2 (2026-09-21)

### Bug Fixes

- Sampling draws from a seeded generator instead of the global one
  ([`8c1862f`](https://github.com/sisinflab/warprec/commit/8c1862f07ff29b87be63037e916f246503758f3d))

### Refactoring

- Shared the entity id mapping, loader construction and worker seeding
  ([`fb2af1c`](https://github.com/sisinflab/warprec/commit/fb2af1ca8cab8b6ad5175c26a4c74ebab391ad61))

### Testing

- Added regression tests for seeded sampling
  ([`6354530`](https://github.com/sisinflab/warprec/commit/635453084f72d657c93abc08235d0c7c85675495))


## v1.7.1 (2026-09-21)

### Bug Fixes

- AFM no longer recomputes the item-independent field pairs per candidate
  ([`163c333`](https://github.com/sisinflab/warprec/commit/163c33320b1858f5b3320127e13908a6899063fb))

- Configured sequence pooling now reaches the context models
  ([`5325620`](https://github.com/sisinflab/warprec/commit/5325620aab414bf79ed8c70173b9b9b7f22a2e1c))

- Context models gather the catalogue once per evaluation instead of per user batch
  ([`b5fd2bd`](https://github.com/sisinflab/warprec/commit/b5fd2bd20ad81ee5e790de5600eaee8374fd8b3d))

- Multi-valued contexts no longer break the seen-item index
  ([`a95ff0a`](https://github.com/sisinflab/warprec/commit/a95ff0af2a889817cd8d67d36dea697268ab768d))

- Resolved the catalogue gather device through the item embedding
  ([`a326342`](https://github.com/sisinflab/warprec/commit/a32634259bf71daf2b6199558825301b261bb7f5))

### Chores

- Moved the whole-package linters to the push hook and added coverage
  ([`6084287`](https://github.com/sisinflab/warprec/commit/60842874c93e575fd4bdde037e350e22301ce1ff))

- Re-enabled the too-many-locals check at a threshold the codebase holds
  ([`45a3081`](https://github.com/sisinflab/warprec/commit/45a308117e2d2f48c58039cb3315fc032c57ab80))

### Documentation

- Documented every configuration keyword and refreshed the reference config
  ([`6e44493`](https://github.com/sisinflab/warprec/commit/6e44493da3cf017193ed792f412d9a8c5a07b9bf))

### Refactoring

- Collapsed the data entity constructors onto shared schema values
  ([`b35698f`](https://github.com/sisinflab/warprec/commit/b35698f45eb349e88f9190a6482ab2ce3a491a4d))

- Collapsed the splitter signatures onto column labels and a split spec
  ([`612be9c`](https://github.com/sisinflab/warprec/commit/612be9ca812fd1628549332e0d3386d1aa4f3833))

- Moved the training signal options into their own configuration section
  ([`f8085ce`](https://github.com/sisinflab/warprec/commit/f8085ce3d3062146991f605c2e49f9095e1ab89c))

### Testing

- Added behavioural tests for splitting, filtering, reading, writing and resume
  ([`3cf1aad`](https://github.com/sisinflab/warprec/commit/3cf1aad62c4ef36b4c79e21f3dd6f7dfff82e070))


## v1.7.0 (2026-09-18)

### Bug Fixes

- Bounded the AddEASE and CEASE alpha to a convex combination
  ([`dc5d070`](https://github.com/sisinflab/warprec/commit/dc5d070d2868c25aa2df98d25e0746889eba2382))

- Read the side information with its own format, columns and item dtype
  ([`888ad71`](https://github.com/sisinflab/warprec/commit/888ad715874312967c5a1d4f1188caaf96ee27f3))

### Chores

- Removed unused comments
  ([`a69dff2`](https://github.com/sisinflab/warprec/commit/a69dff2078663cbbce4a7a3232861ad6883681b5))

### Documentation

- Updated the algorithm count to the 73 models actually shipped
  ([`f37b8f2`](https://github.com/sisinflab/warprec/commit/f37b8f239999f15b757a05bfbf724e62ef3dbbfb))

### Features

- Added multi-valued context fields pooled into a single field vector
  ([`e6951e2`](https://github.com/sisinflab/warprec/commit/e6951e28c4ce5987ec317ed9fd2243b41ec99f16))

- Added numeric context fields kept as values instead of categories
  ([`4f2195a`](https://github.com/sisinflab/warprec/commit/4f2195acd697fca67bd6005d84b29b049676ad2c))

- Added popularity-based negative sampling alongside the uniform default
  ([`ad39a30`](https://github.com/sisinflab/warprec/commit/ad39a301bcfdc9cdf9e9faf03e16b1b03ab013d2))

- Added the option to keep items that carry only side information
  ([`d68ad7c`](https://github.com/sisinflab/warprec/commit/d68ad7cd23139a41283ba4c766518d098f03d86e))


## v1.6.2 (2026-09-18)

### Bug Fixes

- Fixed MacridVAE crashing on its first training step
  ([`f60cb0f`](https://github.com/sisinflab/warprec/commit/f60cb0f7076134b82ff69474e1b418f48ffbf6ef))

- Made closed-form models restorable from a checkpoint alone
  ([`e09ef0c`](https://github.com/sisinflab/warprec/commit/e09ef0cee9b0bd06997983b8544e95a6c566a872))

### Chores

- Anchored the ignore patterns so the test suite and warprec/data are versioned
  ([`182090c`](https://github.com/sisinflab/warprec/commit/182090caa550a8b4c5796ca45ad75f35cf1b3894))

- Removed the test ignore patterns now that the suite is versioned
  ([`c0e71b9`](https://github.com/sisinflab/warprec/commit/c0e71b98508f8506c86ca39e4d15994aa20f67a3))

### Continuous Integration

- Added a mandatory Tests workflow and gated the release on it
  ([`8a7289e`](https://github.com/sisinflab/warprec/commit/8a7289e233f819635dd71fb686b7261db29addd7))

- Ran the linting and the tests in parallel before the release
  ([`6d9c91b`](https://github.com/sisinflab/warprec/commit/6d9c91be5841fbc6ee480baf549f99ca50648f69))

### Testing

- Added smoke coverage for every registered model
  ([`c7d1bec`](https://github.com/sisinflab/warprec/commit/c7d1bec489e0f223a6341019ffa30efc24860a8a))

- Pinned the ranking and rating metrics to hand-computed values
  ([`19ea205`](https://github.com/sisinflab/warprec/commit/19ea20524965eaa9295ec5bbfee93c01b3e0c574))


## v1.6.1 (2026-09-18)

### Bug Fixes

- Fixed statistical significance tests crashing when building the results frame
  ([`c5a159d`](https://github.com/sisinflab/warprec/commit/c5a159dd27a3eccb46a5358ffd6e4a8697b2cb35))

### Chores

- Cleaned up mechanical linting findings across the codebase
  ([`fdb5f46`](https://github.com/sisinflab/warprec/commit/fdb5f467f73b5bd1027cc94b1f4e531136219bf1))

- Collapsed exploded configuration arguments into config slices
  ([`357afdf`](https://github.com/sisinflab/warprec/commit/357afdf786d8deb5058bf32eada8a0652d324916))

- Extracted shared base classes for the paired novelty and bias metrics
  ([`8730919`](https://github.com/sisinflab/warprec/commit/8730919d17449d2b64314aa504ecf94c7ca64b19))

- Extracted the shared pipeline lifecycle into a common module
  ([`ff1ca24`](https://github.com/sisinflab/warprec/commit/ff1ca24f0d2a48c531fe6f0ef469b8a6cd544ad5))


## v1.6.0 (2026-09-18)

### Bug Fixes

- Added an explicit duplicate policy when building the interaction matrix
  ([`c6f24d2`](https://github.com/sisinflab/warprec/commit/c6f24d2a229851c63a88fa1d85229b4a73c30981))

- Added need_context validation for context-aware models
  ([`183e013`](https://github.com/sisinflab/warprec/commit/183e0136ca7bd0d0088b12f080eafb98c04425e8))

- Zeroed embedding padding rows after weight initialization
  ([`ed87094`](https://github.com/sisinflab/warprec/commit/ed87094e2027be04903397a50a89beebd9654592))

### Documentation

- Update documentation for contextual data, duplicate policy and seen-item masking
  ([`f35e5f5`](https://github.com/sisinflab/warprec/commit/f35e5f54c120fdba1f7ccb12343243d3418ebc3d))

### Features

- Context-aware models now train and evaluate on interaction rows
  ([`f3d014f`](https://github.com/sisinflab/warprec/commit/f3d014f50a031a4da8923490dfec548448f8f960))


## v1.5.12 (2026-09-17)

### Bug Fixes

- Fixed content-based models side matrix integration and TF-IDF weighting
  ([`00b4fff`](https://github.com/sisinflab/warprec/commit/00b4fff3ea20b40eb3713f02cc5910321944246f))

### Documentation

- Update documentation for side information and model parameters in content-based and hybrid
  recommenders
  ([`e5577cc`](https://github.com/sisinflab/warprec/commit/e5577cc7b78819cc89e425b67f9b9424067570d2))


## v1.5.11 (2026-09-15)

### Bug Fixes

- Fixed resumed trials losing their history and the epoch ending during a pause
  ([`48a02ab`](https://github.com/sisinflab/warprec/commit/48a02ab726b39291765372a76e7f4d6392610123))

- Fixed resumed trials missing their last epoch, early stopping stop and truncated result lines
  ([`c1f3cc5`](https://github.com/sisinflab/warprec/commit/c1f3cc59841add5aaecc0166398947f404467e0a))


## v1.5.10 (2026-09-14)

### Bug Fixes

- Fixed paused sweeps hanging with W&B and losing CodeCarbon emissions
  ([`d239b95`](https://github.com/sisinflab/warprec/commit/d239b954a7e8e218fe6c6974c34f8192e268d596))


## v1.5.9 (2026-09-14)

### Bug Fixes

- Fixed ASHA pruning fewer trials after a resume
  ([`53acafa`](https://github.com/sisinflab/warprec/commit/53acafa34c6c2d876d1fb4f81e2896bd9695513f))

- Fixed BOHB sweeps failing on reports without completed_epochs
  ([`ed10456`](https://github.com/sisinflab/warprec/commit/ed10456f03132f4c367e0196e4a7627861ee668a))


## v1.5.8 (2026-09-14)

### Bug Fixes

- Fixed cross-validation failing for models without hyperparameters
  ([`4bc3731`](https://github.com/sisinflab/warprec/commit/4bc3731c849fe1bbaf3b7e640a4f32fceaa8b8ef))

- Fixed resumed trials restarting from their first epoch
  ([`4712b68`](https://github.com/sisinflab/warprec/commit/4712b68ef0c78951262c7c62f29e8ab4209e7cda))


## v1.5.7 (2026-09-12)

### Bug Fixes

- Fixed random and grid search ignoring max_concurrent_trials
  ([`14a974a`](https://github.com/sisinflab/warprec/commit/14a974acfe1402f14a67e6697895d7b83cba8a52))


## v1.5.6 (2026-09-12)

### Bug Fixes

- Fixed random and grid search ignoring the configured seed
  ([`fec265d`](https://github.com/sisinflab/warprec/commit/fec265de2f5ad466f901d2adb000ac393871bc75))


## v1.5.5 (2026-09-10)

### Bug Fixes

- Fixed knn models which used dense similarity matrices instead of sparse
  ([`d3ca8ae`](https://github.com/sisinflab/warprec/commit/d3ca8ae2e3a0ec12a7b4d42fa7eb8b238266e8b4))


## v1.5.4 (2026-09-10)


## v1.5.3 (2026-09-09)

### Bug Fixes

- Fixed rating metrics inf error
  ([`1126878`](https://github.com/sisinflab/warprec/commit/1126878961219d26a6c08ad8fbd26241a7475e80))


## v1.5.2 (2026-09-04)

### Bug Fixes

- Updated dependencies
  ([`ba3b563`](https://github.com/sisinflab/warprec/commit/ba3b563a73484a706499b3514fd799212d2a9d2a))

### Continuous Integration

- Added specific check for lock file to fast fail PR merges
  ([`9d2cb86`](https://github.com/sisinflab/warprec/commit/9d2cb86eb2cf201f5aab00dd452fa8555d4d8fca))

- Updated CI to solve race condition of docstring_parser
  ([`4b2b1c7`](https://github.com/sisinflab/warprec/commit/4b2b1c7b4a8e4e691ac673dedaee32bbc995f7ed))


## v1.5.1 (2026-09-03)

### Bug Fixes

- Removed PyG dependency from graph recommendation models
  ([`f559a61`](https://github.com/sisinflab/warprec/commit/f559a61208c001f84f325a1b010f5fca92fb88f6))

### Chores

- Lightweight linting process
  ([`82ff5ac`](https://github.com/sisinflab/warprec/commit/82ff5acd3340bff929eb126bab17a4c13390130d))

### Documentation

- Updated documentation and env files with new dependency
  ([`0ba2b35`](https://github.com/sisinflab/warprec/commit/0ba2b35b1264b995bc2896023a7dfd3e58eeb1f5))


## v1.5.0 (2026-09-03)

### Chores

- Added correctly the 'all' extra
  ([`8e721b9`](https://github.com/sisinflab/warprec/commit/8e721b9ec8b1d7f42290514d5e6c1e617edfc8a2))

### Continuous Integration

- Lightweight CI
  ([`4dc7176`](https://github.com/sisinflab/warprec/commit/4dc7176f8e92bc7eaaf2f08ab098b164f5b05702))

### Documentation

- Minor changes to documentation
  ([`6846a17`](https://github.com/sisinflab/warprec/commit/6846a174377dd58cfd76c5461196513f17912dd2))

- Updated docstrings
  ([`d169c63`](https://github.com/sisinflab/warprec/commit/d169c637aa4c2b0bd71d0ec2595947cc889acb31))

### Features

- Added BOHB scheduler
  ([`71eb63d`](https://github.com/sisinflab/warprec/commit/71eb63d1a5a541f6b69251e3b44cbf2e20d9dfe6))

- Added MediaStoppingRule scheduler
  ([`bb80fe0`](https://github.com/sisinflab/warprec/commit/bb80fe0d3648dab4023ecd03380eef92084b50c0))

- Added pause and resume options for train runs
  ([`385358e`](https://github.com/sisinflab/warprec/commit/385358ed5f4586088babbec3a09c3ed5fa1ba282))


## v1.4.8 (2026-08-13)

### Bug Fixes

- Removed an unnecessary comment regarding 'n_startup_trials' in the OptunaWrapper class
  ([`3ff68fb`](https://github.com/sisinflab/warprec/commit/3ff68fbec4f1c5e055241fe3a7b0f1bf0faed22c))

### Chores

- Added n_startup_trials configuration for Bayesian search algorithms
  ([`29442d6`](https://github.com/sisinflab/warprec/commit/29442d68e949242dfc1981a17a6c1f37416c0b30))

### Documentation

- Added n_startup_trials to optimization properties
  ([`bc34823`](https://github.com/sisinflab/warprec/commit/bc3482385624dfc0c6b2083f4775c5df0c7cd50c))


## v1.4.7 (2026-08-10)

### Bug Fixes

- Tag each row with its trial in CodeCarbonCallback
  ([`6f2a3f0`](https://github.com/sisinflab/warprec/commit/6f2a3f04bbb232d1df7684414e8b31af45391426))


## v1.4.6 (2026-06-03)

### Bug Fixes

- Changed python version dependency to be >= 3.12 version
  ([`8a96a03`](https://github.com/sisinflab/warprec/commit/8a96a0324475cd46f6760663b287cdb0660d83d9))

- CL4SRec model operation vectorization
  ([`9af00e8`](https://github.com/sisinflab/warprec/commit/9af00e88bb493697c1ff78c62d9a61ce07404bd8))

- ESASRec model operation vectorization
  ([`65961b3`](https://github.com/sisinflab/warprec/commit/65961b3887ea78da86172dad069e97db00bb3232))

- LinRec model Q and K scaling factor during normalization
  ([`d79c7ec`](https://github.com/sisinflab/warprec/commit/d79c7ecf5166721c9ce57e35defe6695b1f9b442))

- PopDCL model now applies normalization correctly during predict
  ([`8e98cc3`](https://github.com/sisinflab/warprec/commit/8e98cc3ae81e54d50e576f0341cb3a52db33c814))

### Documentation

- Removed unused hyperparameter from CORE configuration example
  ([`c4888be`](https://github.com/sisinflab/warprec/commit/c4888bec613cda55840da3bf475a2e849501ecc9))


## v1.4.5 (2026-05-22)

### Bug Fixes

- Added address as general configuration parameter
  ([`bac5b93`](https://github.com/sisinflab/warprec/commit/bac5b93aa66d50161aba3ba5a62fd8aa54cbac15))

- Evaluation dataloaders will accept and correctly cache kwargs
  ([`1fa6e13`](https://github.com/sisinflab/warprec/commit/1fa6e132ecdb5913e0a1f189d719b127c569f234))

- Model extended name depends also on original model name to ensure that models with same parameters
  generate the same name extension
  ([`c364ddb`](https://github.com/sisinflab/warprec/commit/c364ddb810e8e3ae91da2725414941c8b152dd74))

### Documentation

- Added ray address to documentation
  ([`b4494a2`](https://github.com/sisinflab/warprec/commit/b4494a2b242543407f1666110b67d3e96d38e7bb))


## v1.4.4 (2026-05-20)

### Bug Fixes

- Fixed bug with Timestamp Slicing splitting strategy which corrupted dataset dimensions
  ([`81aa8b6`](https://github.com/sisinflab/warprec/commit/81aa8b683b4f95fa3d2511ef1727a91a937a824c))

- WarpRec will now log internal alignment filtering on evaluation sets
  ([`f1e85ca`](https://github.com/sisinflab/warprec/commit/f1e85ca426204c4fd67f844c48aa12f6260d9a36))


## v1.4.3 (2026-05-13)

### Bug Fixes

- Model names will be created using coolname based on their parameter hash
  ([`b424f7a`](https://github.com/sisinflab/warprec/commit/b424f7a33deb41472adaeca07a3cb02fff6edbad))

- Trial name during training will be derived from the new naming convention
  ([`86f14da`](https://github.com/sisinflab/warprec/commit/86f14da7c4312fc564fe0198b9ba949d7ade0575))

### Chores

- Added coolname dependency
  ([`d606015`](https://github.com/sisinflab/warprec/commit/d606015f4a057a713cf3b9a3e36d4d013fd4914d))


## v1.4.2 (2026-05-06)

### Bug Fixes

- Added concurrent trial estimation and placement group compute during trial allocation
  ([`3dabb4b`](https://github.com/sisinflab/warprec/commit/3dabb4ba737c36bdfe0231a8f40873f463c588e8))

- Custom Ray Train trial ID to prevent race condition during trial allocation
  ([`8627f52`](https://github.com/sisinflab/warprec/commit/8627f5267f82541599704cf3920a833bf873baf7))

- Removed placement group strategy and delegating resource management to Ray Train
  ([`66c3520`](https://github.com/sisinflab/warprec/commit/66c35201bc73d72949228ac58915dabdb1a5dbde))

### Chores

- Added max_concurrent_trial configuration
  ([`7d1e548`](https://github.com/sisinflab/warprec/commit/7d1e548d58494eadae6d106aae19554c434cffa5))


## v1.4.1 (2026-05-05)

### Bug Fixes

- Added warning message in the swarm pipeline
  ([`750e321`](https://github.com/sisinflab/warprec/commit/750e321bdc349a27cee0f7cca3774f8cbb207a75))

- Corrected PAAC model loss computation
  ([`074d11a`](https://github.com/sisinflab/warprec/commit/074d11aacc4c909400ccb5ce7ce52533df4b7792))

### Documentation

- Added references to the new estimate pipeline
  ([`fcad7b1`](https://github.com/sisinflab/warprec/commit/fcad7b104a66ab9b5d7e03be09976855ee1edac7))


## v1.4.0 (2026-05-04)

### Bug Fixes

- Fixed PAAC model implementation to correctly reflect original paper formulation
  ([`057b727`](https://github.com/sisinflab/warprec/commit/057b727d37cdc621562e4cc094233ddb91c15f21))

- Removed max trial constraint
  ([`d0be3be`](https://github.com/sisinflab/warprec/commit/d0be3beb719fbb5cc6f4071ea599a467fcf4f97b))

- RP3Beta model initialization
  ([`b1e002e`](https://github.com/sisinflab/warprec/commit/b1e002e8d3510cb9f1c723618e21ed84c7cbe16e))

### Documentation

- Added new models to the documentation
  ([`bbead3c`](https://github.com/sisinflab/warprec/commit/bbead3cf89d9a2424979fa1c922d81d4ed10649f))

### Features

- Added bsarec model implementation
  ([`af91531`](https://github.com/sisinflab/warprec/commit/af915318eaf9b4fb73ded1d0b71d22471b2fcdf3))

- Added cl4srec model implementation
  ([`1e26bee`](https://github.com/sisinflab/warprec/commit/1e26bee42c01d02ccd0d5d703dccbdd3a8c90293))

- Added duorec model implementation
  ([`21a7345`](https://github.com/sisinflab/warprec/commit/21a7345bfed7744eeff54ebb609d95ce61dd4e55))

- Added esasrec model implementation
  ([`2390ce9`](https://github.com/sisinflab/warprec/commit/2390ce97f21dd7ff519d1e11d9a275a020609adc))

- Added iALS model implementation
  ([`29b583d`](https://github.com/sisinflab/warprec/commit/29b583d3916a9e890321bf2a31204a84009b74ec))

- Added iALS2008 model implementation
  ([`11b5eed`](https://github.com/sisinflab/warprec/commit/11b5eed8eda9888df2e05be5b443a01f2d86fa53))

- New dataloader for same target sequential data
  ([`2da35bf`](https://github.com/sisinflab/warprec/commit/2da35bf1e640830a705bc6e5aeec10a4f251cd42))


## v1.3.2 (2026-04-29)

### Bug Fixes

- MACRMF parameter validation fixed
  ([`0f98503`](https://github.com/sisinflab/warprec/commit/0f98503b402a2fd6c04d595c251041be1cb6d14f))

- Temporal Decay KNN models parameter validation fixed
  ([`cbea62b`](https://github.com/sisinflab/warprec/commit/cbea62bcc9f43d8e3507ef37e62c894c59c2fc8a))

- Train and Swarm pipeline will assign a fallback value to number of GPUs for cuda models with no
  specified number of cuda devices per trial
  ([`5d2b4d7`](https://github.com/sisinflab/warprec/commit/5d2b4d7f4cf50bf489621504e136abb6894c96ba))

### Documentation

- Updated model taxonomy and counting
  ([`94a2c0f`](https://github.com/sisinflab/warprec/commit/94a2c0fa9f30bff433f549281c62e67ef54363cf))


## v1.3.1 (2026-04-23)

### Bug Fixes

- Full evaluation will now iterate over only the test set, not the full set of users and items
  ([`505853a`](https://github.com/sisinflab/warprec/commit/505853ae6610a7f33721197bb4e37000ff9b3dc7))


## v1.3.0 (2026-04-22)

### Bug Fixes

- Correct ASHA initialization
  ([`a9669ed`](https://github.com/sisinflab/warprec/commit/a9669ed9067989e8a56edb1a189b997ad727a3c5))

- Correctly initialize optimization metric for bayesian strategies
  ([`4b9299e`](https://github.com/sisinflab/warprec/commit/4b9299eb2119dc7955577851ec95ee10861b5617))

- Correctly loading custom modules on remote worker nodes
  ([`7e0b168`](https://github.com/sisinflab/warprec/commit/7e0b1687e119dcfd1042eb4367e742c74ccf0e2d))

- Correctly set reproducibility after final evaluation model de-serialization
  ([`f855350`](https://github.com/sisinflab/warprec/commit/f8553505c7f5ed899fba26f3a6da6dd9f2847598))

- Metrics will not be validated with config, allowing custom metrics to be correctly imported
  ([`d2867a0`](https://github.com/sisinflab/warprec/commit/d2867a07e511ac5e597de1194a29d5782d584a51))

- Serialization error of Pop model
  ([`64fb583`](https://github.com/sisinflab/warprec/commit/64fb583bb49697630ce319ebdd1d2c2f3a494658))

- Tuning process will now account for driver function resources during CPU-bound optimizations
  ([`f2c6938`](https://github.com/sisinflab/warprec/commit/f2c693873caa3a20434ec391051c6d5521f26f8d))

### Documentation

- Added ASHA scheduler example usage
  ([`b514b11`](https://github.com/sisinflab/warprec/commit/b514b11c31b3bff9d919ad3b0cf5fe75cc5d349b))

- Added context label in the configuration setting
  ([`134ef19`](https://github.com/sisinflab/warprec/commit/134ef197110a3093f8c0f905124349946b51bc49))

- Updated documentation with new models
  ([`290127e`](https://github.com/sisinflab/warprec/commit/290127e137ef12226e26cc53b2b90a6a62858428))

### Features

- Added ItemKNN-TD model implementation
  ([`6c01021`](https://github.com/sisinflab/warprec/commit/6c01021b91e9e66654aa5fc5a4a0edb2557bbe60))

- Added MACRGCN model implementation
  ([`98bf4e8`](https://github.com/sisinflab/warprec/commit/98bf4e84643f3e65b1524f0ac645fee4713d3d7e))

- Added MACRMF model implementation
  ([`91d162a`](https://github.com/sisinflab/warprec/commit/91d162a3bc92647a493168170c48e3ce3b9681f6))

- Added PAAC model implementation
  ([`c2f5c15`](https://github.com/sisinflab/warprec/commit/c2f5c159e3f36e1574f80032ecade643491f02a9))

- Added PopDCL model implementation
  ([`0a182a0`](https://github.com/sisinflab/warprec/commit/0a182a07c043988c44e72125ecb1f611a2bcd882))

- Added RecDCL model implementation
  ([`738404a`](https://github.com/sisinflab/warprec/commit/738404ac0e4cecd4881d0643bb406c82bb06f6b0))

- Added SimGCL model implementation
  ([`abba348`](https://github.com/sisinflab/warprec/commit/abba34881ec2a129fc16f14456775430ec3bb97d))

- Added SimRec model implementation
  ([`37a7257`](https://github.com/sisinflab/warprec/commit/37a72579868a2541d68cd9bde713509254c45645))

- Added STAN model implementation
  ([`79cc29a`](https://github.com/sisinflab/warprec/commit/79cc29a54c8bbe048490a44e9f01bf9c58b9b774))

- Added UserKNN-TD model implementation
  ([`3034ad5`](https://github.com/sisinflab/warprec/commit/3034ad5b6c749a0a7c98c254eba79d50c31090c8))

- Codecarbon local logging will be saved in WarpRec experiment directory
  ([`6d8ffff`](https://github.com/sisinflab/warprec/commit/6d8ffff610e9af8f305a7af7281abc552507d038))


## v1.2.2 (2026-04-15)

### Bug Fixes

- Move remote evaluated metrics to cpu to avoid CUDA errors on driver node
  ([`5361e3a`](https://github.com/sisinflab/warprec/commit/5361e3a2a00462de702182478735706106523d24))


## v1.2.1 (2026-04-14)

### Bug Fixes

- Correct invalidation of graph recommenders local cache
  ([`c940e33`](https://github.com/sisinflab/warprec/commit/c940e33e0eecd9706fba409494b2ec01f243fd67))

### Documentation

- Added llms-txt plugin
  ([`dda4a22`](https://github.com/sisinflab/warprec/commit/dda4a22f6f1fa6c02455e13a326a8f8ff6dc6f08))


## v1.2.0 (2026-04-09)

### Bug Fixes

- Reduces resources requested by the driver function
  ([`f863b48`](https://github.com/sisinflab/warprec/commit/f863b48c0bfbf69847305a7c75d27a223321f6e8))

### Documentation

- Added data preparation resources configuration
  ([`8b2215f`](https://github.com/sisinflab/warprec/commit/8b2215fb766c433af8cf9ce1c194ef41c9e23b1c))

- Added documentation of swarm pipeline
  ([`e0bf466`](https://github.com/sisinflab/warprec/commit/e0bf4660a18970fe96c37356df8de67ba43f3f97))

### Features

- Added new pipeline "swarm"
  ([`c9abea6`](https://github.com/sisinflab/warprec/commit/c9abea6e04d7f34774285d984fae897d9be413e5))

- Added remote functions to offload execution to Ray cluster
  ([`c379638`](https://github.com/sisinflab/warprec/commit/c379638db859a0826acb9af839592b35a6f4a6a0))


## v1.1.3 (2026-04-03)

### Bug Fixes

- Correct metric reporting for non iterative recommenders
  ([`e26c837`](https://github.com/sisinflab/warprec/commit/e26c8379f5298039660202871915e0f381aede01))

- Metric report during training will accept non-tensors metrics
  ([`83d8c98`](https://github.com/sisinflab/warprec/commit/83d8c98a7e7ed0da819c727aaae6673dd9c2ab6f))


## v1.1.2 (2026-04-03)

### Bug Fixes

- Correctly create the instance of the best model after the training is complete
  ([`79cc2b6`](https://github.com/sisinflab/warprec/commit/79cc2b6d0ac780d4d6be372f8f5dc9d1bad19a36))


## v1.1.1 (2026-04-02)

### Bug Fixes

- Added label selector to optimization configuration
  ([`93172af`](https://github.com/sisinflab/warprec/commit/93172af4a2c6b486d92fe7ca5f0a02019c6cf8ef))

### Chores

- Linting
  ([`919f925`](https://github.com/sisinflab/warprec/commit/919f92503116a1c6d38eef6241ec2bfc5af12267))

- Updated lock file
  ([`ef7babb`](https://github.com/sisinflab/warprec/commit/ef7babb85e3d1b422fbc69178466ed57d6c844e4))

- Updated Ray dependency minimum version
  ([`e3a9e4d`](https://github.com/sisinflab/warprec/commit/e3a9e4d59286a6153a603df29d4db645a07c4ccf))

### Documentation

- Added label selector to documentation
  ([`a41c69b`](https://github.com/sisinflab/warprec/commit/a41c69b06f69f84e915834a70d8ef355f55bffc1))

- Fixed api reference
  ([`d352aa0`](https://github.com/sisinflab/warprec/commit/d352aa0c448da5217a2f0d57e77a5bfdb19cda43))


## v1.1.0 (2026-04-02)

### Bug Fixes

- Added validation_step hook to base model interface
  ([`a10951f`](https://github.com/sisinflab/warprec/commit/a10951fcc63a45710bad0d9e9a636622e9b83afc))

- Correct initialization of Evaluator during special conditions
  ([`f273fd5`](https://github.com/sisinflab/warprec/commit/f273fd56b9609771098a60c72e49314db0f44dd4))

- Explicit declaration of different checkpoint configuration in Trainer
  ([`cca8159`](https://github.com/sisinflab/warprec/commit/cca815961684e8f4ad03f6ee71b5c8ef571f7ebc))

- Fixed checkpoint retrieval and result logging
  ([`507e234`](https://github.com/sisinflab/warprec/commit/507e23432ec3d2ac782301cf786879cc8cce4d84))

- Moved early stopping inside integration callback
  ([`ba2fa6b`](https://github.com/sisinflab/warprec/commit/ba2fa6b7c9eb6778f75ca83c2dff0af672400d39))

- Moved optimizer initialization at model level
  ([`7798187`](https://github.com/sisinflab/warprec/commit/7798187733d672194a16337b69cf22318bdd7614))

### Chores

- Added mkdocs to dev dependencies
  ([`77c8e5d`](https://github.com/sisinflab/warprec/commit/77c8e5d69d81769397bdbefe5c7a76845da741d0))

- Added optimizer configuration to model config
  ([`57257fe`](https://github.com/sisinflab/warprec/commit/57257fe1f733e875d1e68fac6db2ec6a82e06aaa))

- Added optimizer registry
  ([`29820c5`](https://github.com/sisinflab/warprec/commit/29820c54f7f38f16f55d66e069a28c2d06ebae1d))

- Added PyTorch Lightning dependency
  ([`279681e`](https://github.com/sisinflab/warprec/commit/279681e3e97e690e680964355ebbb1359925fea5))

- Added to model interface method to set optimization parameters
  ([`b5d4181`](https://github.com/sisinflab/warprec/commit/b5d418181af440595465af8859d8445dbd4e2b04))

- Removed deprecated import
  ([`c8afd83`](https://github.com/sisinflab/warprec/commit/c8afd83034977d7f106867de0468b90e89dad805))

- Removed Ray environment variable from train pipeline
  ([`8b12a9a`](https://github.com/sisinflab/warprec/commit/8b12a9a60e0ec81c69057dbebba2812c91e0bd38))

- Updated lock hashing
  ([`0336da0`](https://github.com/sisinflab/warprec/commit/0336da018e4e4e86c7ae2101669684d5ab9a29f1))

### Code Style

- Changed loss logging naming
  ([`6757399`](https://github.com/sisinflab/warprec/commit/6757399e74f0060b3eb44203698fb1e8b37d543f))

### Documentation

- Added poetry to official doc
  ([`fe96beb`](https://github.com/sisinflab/warprec/commit/fe96beb54539b7b12bb27edbfc630d2c76edcd70))

- Added poetry to README
  ([`cf269a5`](https://github.com/sisinflab/warprec/commit/cf269a55d447ff82ccf70690698e99e4f75d6f59))

- Added reference to optimizer configuration
  ([`d9f3b45`](https://github.com/sisinflab/warprec/commit/d9f3b45526d3e412345ff74955db886e544627bf))

- Cleaned README
  ([`ed93997`](https://github.com/sisinflab/warprec/commit/ed939975b7c1badaadaa6419e2dd372271552099))

- Fixed bash section in poetry installation guide
  ([`107e030`](https://github.com/sisinflab/warprec/commit/107e030dc49521052b35c98bd92ea808f99179d6))

### Features

- Added hook on_save_checkpoint to recommender model interface
  ([`9879fce`](https://github.com/sisinflab/warprec/commit/9879fce341508e7773b2474fc83a0b1ed6483e13))

- Added optimizer customization to main pipelines
  ([`bf46649`](https://github.com/sisinflab/warprec/commit/bf46649eac6f974883a7b6d8bb6003095f3771e5))

- Added PyTorch Lightning callback implementation on validation
  ([`0cfadaa`](https://github.com/sisinflab/warprec/commit/0cfadaa806aad13e27ce3884c72647f86809de17))

- Added PyTorch Lightning model integration
  ([`50afd52`](https://github.com/sisinflab/warprec/commit/50afd527ef34787b0ce8a014a0cb8e9484fa6155))

- Added WarpRec and Lightning integration callback
  ([`086bb35`](https://github.com/sisinflab/warprec/commit/086bb35a5262cd37eb645b03754f30223a086bb6))

- Unified objective function logic (CPU, GPU and DDP) and integrated Lightning Trainer
  ([`beee73e`](https://github.com/sisinflab/warprec/commit/beee73e6984300074d86975f806026cf7740aa00))

- Updated design pipeline with standard Lightning Trainer
  ([`826b9e3`](https://github.com/sisinflab/warprec/commit/826b9e37e5175bbe1e012ccceb51084f88218091))

- Updated train pipeline with standard Lightning Trainer
  ([`5396d2a`](https://github.com/sisinflab/warprec/commit/5396d2a7ea11cfe2d3d78c060b3d198ce76611cd))

### Refactoring

- Implemented back the loss, best score and memory logging inside Tuner
  ([`966e619`](https://github.com/sisinflab/warprec/commit/966e61981ee6140e7a124f2d27ad651482c2778d))

- Moved evaluation data loading logic at dataset level
  ([`0fe3c01`](https://github.com/sisinflab/warprec/commit/0fe3c014dff80258e350eef02fce0f2b5de04d3b))

- Removed loops utility
  ([`eee70ad`](https://github.com/sisinflab/warprec/commit/eee70adb4017408dcb5c56992ae6e792c54d70bc))

- Updated model interfaces
  ([`d6fba58`](https://github.com/sisinflab/warprec/commit/d6fba58bcb7eeaa6d9ce2bc4737a8abea672b65e))

- Updated Trainer with new Ray Train + Ray Tune + Lightning integration
  ([`070be1f`](https://github.com/sisinflab/warprec/commit/070be1f9da648b52635c642bdf24d10fa842549f))

- Using RayTrainReportCallback to correctly report metrics and checkpoints
  ([`5ce38f5`](https://github.com/sisinflab/warprec/commit/5ce38f5c5704da6705c34ebf9be5f9753017e1a6))


## v1.0.1 (2026-03-20)

### Bug Fixes

- **entrypoint**: Added main warprec entrypoint
  ([`94b4cf7`](https://github.com/sisinflab/warprec/commit/94b4cf771cbf2771ed612cb5e719545479df1a9b))

### Code Style

- Typo
  ([`829f16f`](https://github.com/sisinflab/warprec/commit/829f16f2b347484a23818fcedbaddbad4f877e44))

### Documentation

- Updated official docs installation guide
  ([`8aa316b`](https://github.com/sisinflab/warprec/commit/8aa316bdf2263219fa909485779109549cb2631c))

- Updated README
  ([`f2f1891`](https://github.com/sisinflab/warprec/commit/f2f189128e1e6bc7152ab017452481b888a1a8ed))

- Updated README installation guide
  ([`ad65a8c`](https://github.com/sisinflab/warprec/commit/ad65a8cad1496cef95ba45bb5c552b6e7aa354b2))


## v1.0.0 (2026-03-19)

- Initial Release
