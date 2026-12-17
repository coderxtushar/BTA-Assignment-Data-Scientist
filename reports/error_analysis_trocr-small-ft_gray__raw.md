# Error analysis — `trocr-small-ft_gray` / policy `raw`

Validation block, n = 889, out-of-fold predictions. Strict identity.

## Outcomes

| outcome | n | share |
|---|---|---|
| correct | 474 | 53.3% |
| invalid | 357 | 40.2% |
| dangerous | 58 | 6.5% |

## Raw OCR outcome (rows) → decoded outcome (columns)

| raw \ decoded | correct | dangerous | invalid |
|---|---|---|---|
| correct | 474 | 0 | 0 |
| dangerous | 0 | 58 | 0 |
| invalid | 0 | 0 | 357 |

## Dangerous substitutions (ground truth → predicted valid name)

58 dangerous predictions; edit distance distribution: 1:37, 2:10, 3:7, 4:1, 5:1, 6:1, 8:1

| ground truth | predicted | count | edits | GT seen in train | loose-identical (formatting only) |
|---|---|---|---|---|---|
| xanra | xanna | 3 | 1 | False | False |
| zymet pro | zymef pro | 2 | 1 | False | False |
| derolon | desolon | 2 | 1 | True | False |
| filwel | filmet | 2 | 2 | False | False |
| d-cop | d-cap | 2 | 1 | False | False |
| tesfro max | telfro max | 1 | 1 | False | False |
| nufvw | nufw | 1 | 1 | False | False |
| feeviu | secrin | 1 | 4 | False | False |
| delfnj | delfrz | 1 | 2 | False | False |
| toramex | torax | 1 | 2 | False | False |
| zymet | zymef | 1 | 1 | False | False |
| delfraf | delfrz | 1 | 2 | False | False |
| neclufe | reelife | 1 | 3 | False | False |
| don a | don-a | 1 | 1 | True | True |
| delcalen | defalin | 1 | 3 | False | False |
| don-a | don a | 1 | 1 | True | True |
| dexter.60 | dexter 60 | 1 | 1 | False | True |
| devixil | denixil | 1 | 1 | False | False |
| texfro max | telfro max | 1 | 1 | False | False |
| zymetpro | zymef pro | 1 | 2 | False | False |
| tab.neuro | tab. neuro-b | 1 | 3 | False | False |
| proindof | prindof | 1 | 1 | False | False |
| max pro | maxpro | 1 | 1 | False | True |
| enjard | emjard | 1 | 1 | False | False |
| rcef-dx | reef-dx | 1 | 1 | False | False |
| xinc-b | xinc b | 1 | 1 | True | True |
| rexlife | reelife | 1 | 1 | False | False |
| tnplwpln | tryptin plus | 1 | 8 | False | False |
| flexinor | hexinor | 1 | 2 | False | False |
| nexemig | neuro-b | 1 | 5 | False | False |

- 49/58 dangerous predictions are on images whose true name never occurs in the train portion (the policy snapped an unseen name onto a known one).
- 9/58 differ from the truth only by punctuation/spacing (label-formatting noise).

## By training frequency of the true name

| bucket | n | correct | abstain | invalid | dangerous |
|---|---|---|---|---|---|
| unseen | 429 | 23.5% | 0.0% | 65.0% | 11.4% |
| 1-2 | 202 | 75.7% | 0.0% | 21.3% | 3.0% |
| 3-9 | 187 | 81.8% | 0.0% | 17.6% | 0.5% |
| 10+ | 71 | 94.4% | 0.0% | 2.8% | 2.8% |

## Examples (raw OCR vs decoded)

| file | ground truth | raw OCR | decoded | outcome |
|---|---|---|---|---|
| P1116.jpg | Dexter | Dexter | Dexter | correct |
| P1121.jpg | uliv | uliv | uliv | correct |
| P1122.jpg | Clacef | clacef | clacef | correct |
| P1123.jpg | Paloxi | Paloxi | Paloxi | correct |
| P1125.jpg | m-lucas 10 | m-lucas 10 | m-lucas 10 | correct |
| P1126.jpg | Dexter 60 | Dexter 60 | Dexter 60 | correct |
| P1149.jpg | Tesfro max | Telfro max | Telfro max | dangerous |
| P1163.jpg | Zymet Pro | Zymef Pro | Zymef Pro | dangerous |
| P1168.jpg | Nufvw | Nufw | Nufw | dangerous |
| P1173.jpg | feeviu | Secrin | Secrin | dangerous |
| P1174.jpg | Delfnj | Delfrz | Delfrz | dangerous |
| P1185.jpg | Toramex | Torax | Torax | dangerous |
| P1117.jpg | Clavusef 500 | Clavusf 50 | Clavusf 50 | invalid |
| P1118.jpg | m-lucas 10 | m-luka 10 | m-luka 10 | invalid |
| P1120.jpg | Delfian | Defacap | Defacap | invalid |
| P1124.jpg | Domin | Dzymine | Dzymine | invalid |
| P1127.jpg | uliv 150 | uliv 10 | uliv 10 | invalid |
| P1134.jpg | Calboral DX | Nalcorol-Dx | Nalcorol-Dx | invalid |
