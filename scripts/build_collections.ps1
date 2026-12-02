# Build one Qdrant collection per chunking config used in eval/experiments.yaml.
# Online pipeline stays available meanwhile (ingestion is a separate container).
$configs = @(
  @{size=512;  overlap=0.10},
  @{size=256;  overlap=0.10},
  @{size=1024; overlap=0.10},
  @{size=512;  overlap=0.0},
  @{size=512;  overlap=0.20}
)
foreach ($c in $configs) {
  Write-Host "== chunk_size=$($c.size) overlap=$($c.overlap)"
  docker compose --profile tools run --rm ingestion-cli --chunk-size $c.size --overlap $c.overlap
}
