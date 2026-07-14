param(
  [string]$InputRoot = "C:\Users\86133\Desktop\original data",
  [string]$OutputRoot = "C:\Users\86133\Desktop\processed data",
  [string]$LabelVersion = "latency_500ms_v1"
)

confusion-data preprocess --input $InputRoot --output $OutputRoot --label-version $LabelVersion
