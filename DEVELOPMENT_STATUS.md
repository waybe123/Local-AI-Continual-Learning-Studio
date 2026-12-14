# Champagne / Dark Walnut · v1.0.0 MVP

CPU Split MNIST, class incremental, 5 tasks × 600 training examples, 3 epochs, 96-unit MLP, AdamW 0.003, 100 reservoir slots, seed 7/21/42. Test accuracy averaged across tasks, then seeds. ± shows population standard deviation in percentage points.

|Method|Final accuracy %|Forgetting pp|BWT pp|Mean s|
|---|---:|---:|---:|---:|
|Naive|13.80 ± 2.07|61.19|−59.25|0.261|
|Replay|40.90 ± 8.82|59.40|−59.40|0.296|
|EWC|18.50 ± 9.21|58.08|−54.31|0.588|
|LwF|17.95 ± 1.77|65.46|−58.38|0.327|
|Joint|90.53 ± 0.80|—|—|0.205|

EWC trailed Naive for seeds 7 and 42. Replay reads 3,600 extra examples per run. At seed 42 the 50-slot buffer reached 38.4% versus 35.7% with 500. Reversing the sequence for 100 slots changed accuracy from 32.95% to 46.0%. A small sample cannot establish a general ranking.

[Seed runs](evidence/seeds.csv) · [Order and capacity](evidence/sensitivity.csv) · [Seed 42 matrices](evidence/metrics.json)

Tests cover metric arithmetic, Fisher and EWC penalty, distillation, replay, updates, frozen evaluation paths, four scenarios, cancellation before updates and saved tensors. Limitations include no dedicated validation partition, no automatic optimization, fixed head grouping, no checkpoint resume, MNIST only as a built-in dataset and no Windows 10 or CUDA test for this application.
