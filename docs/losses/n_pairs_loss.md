# NPairsLoss

[Improved Deep Metric Learning with Multi-class N-pair Loss Objective](https://web.archive.org/web/20200226032409/http://www.nec-labs.com/uploads/images/Department-Images/MediaAnalytics/papers/nips16_npairmetriclearning.pdf)

```python {.signature}
losses.NPairsLoss(**options)
```

**Equation**:

$$
L = \frac{1}{N} \sum_{i=1}^{N} \log\left(1 + \sum_{j \neq i} \exp\left(\mathbf{x}_i^\top \mathbf{x}_j^+ - \mathbf{x}_i^\top \mathbf{x}_i^+\right)\right)
$$

Here the batch provides $N$ pairs $(\mathbf{x}_i, \mathbf{x}_i^+)$ with distinct labels, and the loss is the cross entropy of classifying anchor $i$'s positive among all $N$ positives.

**Implementation notes**: For each label, the first positive pair in index
order, from labels or from `indices_tuple`, forms the
$(\mathbf{x}_i, \mathbf{x}_i^+)$ pair; other samples of that label are ignored.
When no tuple is supplied, pair selection groups the labels with a stable sort
and selects their first two sample indices. Its temporary storage grows linearly
with the batch size, without enumerating unused negative pairs.
For a representative CPU workload of 4,096 float32 embeddings with 128 dimensions
and two samples per class, this reduced median forward time from 261 ms to 31 ms.
The measurement used one thread on an AMD EPYC 9V74, PyTorch 2.14.0, five warmup
steps and 20 measured steps. Backward medians were 52 ms before and 59 ms after,
with substantial run-to-run variation. Process peak RSS fell from 497 MiB to 310 MiB, including the Python and
PyTorch runtime; this is not a tensor-allocator peak or a GPU measurement.
The workload is available through `benchmarks/run.py --case npairs --batch-size
4096 --dimensions 128 --samples-per-class 2 --threads 1`.
For batches with more than two samples per label, use
[NTXentLoss](ntxent_loss.md), which uses every positive pair. With a distance
where smaller means closer, the logits are negated distances. Labels are
required, and `ref_emb` raises `ValueError`.

**Paper settings**: The default distance L2-normalizes the embeddings, so
$\mathbf{x}_i^\top \mathbf{x}_j^+$ is a cosine similarity. The paper uses
unnormalized inner products and penalizes the squared embedding norms. Pass
`distance=distances.DotProductSimilarity()` and an
`embedding_regularizer` such as `regularizers.LpRegularizer(power=2)` for the
paper's formulation.

The paper's hard negative class mining chooses which classes form a batch, so it
runs before this loss. See the
[class mining recipe](../recipes/training.md#n-pairs-hard-negative-class-mining-contract).

**Example**:

```python
import torch
from pytorch_metric_learning import losses

loss_func = losses.NPairsLoss()
embeddings = torch.randn(32, 128, requires_grad=True)
labels = torch.arange(16).repeat_interleave(2)
loss = loss_func(embeddings, labels)
loss.backward()
```

**Default distance**:

- [`DotProductSimilarity(normalize_embeddings=True)`](../distances.md#dotproductsimilarity),
  which L2-normalizes the embeddings.

**Default reducer**:

- [MeanReducer](../reducers.md#meanreducer)

**Reducer input**:

- **loss**: One loss per selected pair, indexed by its anchor's position in
  `embeddings`.
