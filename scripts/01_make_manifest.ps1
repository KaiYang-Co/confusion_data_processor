param(
  [string]$InputRoot = "C:\Users\86133\Desktop\original data",
  [string]$OutputCsv = "work\samples_latency_500ms_v1.csv",
  [string]$LabelVersion = "latency_500ms_v1"
)

confusion-data make-manifest --input $InputRoot --output $OutputCsv --label-version $LabelVersion
