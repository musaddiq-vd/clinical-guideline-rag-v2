# Reproducible Azure CLI provisioning script for v2 Cloud Deployment (Azure Functions)
param(
    [string]$ResourceGroup = "rg-guideline-rag-v2-gravity",
    [string]$Location = "qatarcentral",
    [string]$OpenAILocation = "swedencentral",
    [string]$FunctionLocation = "uaenorth",
    [string]$StorageName = "stguidelineragv2grv",
    [string]$DiName = "di-guideline-rag-v2-gravity",
    [string]$SearchName = "srch-guideline-rag-v2-gravity",
    [string]$AoaiName = "aoai-guideline-rag-v2-gravity",
    [string]$FunctionAppName = "func-guideline-rag-v2-gravity"
)

az group create --name $ResourceGroup --location $Location

az storage account create --name $StorageName --resource-group $ResourceGroup --location $Location --sku Standard_LRS --kind StorageV2
az storage container create --name guidelines-raw --account-name $StorageName --auth-mode login
az storage container create --name guidelines-processed --account-name $StorageName --auth-mode login

az cognitiveservices account create --name $DiName --resource-group $ResourceGroup --location $Location --kind FormRecognizer --sku S0 --custom-domain $DiName
az search service create --name $SearchName --resource-group $ResourceGroup --location $Location --sku basic

az cognitiveservices account create --name $AoaiName --resource-group $ResourceGroup --location $OpenAILocation --kind OpenAI --sku S0 --custom-domain $AoaiName
az cognitiveservices account deployment create --name $AoaiName --resource-group $ResourceGroup --deployment-name text-embedding-3-small --model-name text-embedding-3-small --model-version "1" --model-format OpenAI --sku-capacity 30 --sku-name GlobalStandard
az cognitiveservices account deployment create --name $AoaiName --resource-group $ResourceGroup --deployment-name gpt-5.4-mini --model-name gpt-5.4-mini --model-version "2026-03-17" --model-format OpenAI --sku-capacity 30 --sku-name GlobalStandard

# Create Python 3.11 Linux Azure Function App
az functionapp create `
  --name $FunctionAppName `
  --resource-group $ResourceGroup `
  --storage-account $StorageName `
  --consumption-plan-location $FunctionLocation `
  --runtime python `
  --runtime-version 3.11 `
  --functions-version 4 `
  --os-type Linux
