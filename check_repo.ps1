$token = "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"
$headers = @{"Authorization" = "token $token"; "Accept" = "application/vnd.github.v3+json"}

$response = Invoke-RestMethod -Uri "https://api.github.com/repos/scriptseedXYZ/Chemical_Failure_Predictor" -Headers $headers
Write-Host "Repo:" $response.name
Write-Host "Visibility:" $response.visibility
