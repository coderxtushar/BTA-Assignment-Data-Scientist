# Error analysis — `trocr-small-ft_gray` / policy `deploy_safety_weighted`

Validation block, n = 889, out-of-fold predictions. Strict identity.

## Outcomes

| outcome | n | share |
|---|---|---|
| abstain | 372 | 41.8% |
| correct | 362 | 40.7% |
| invalid | 116 | 13.0% |
| dangerous | 39 | 4.4% |

## Raw OCR outcome (rows) → decoded outcome (columns)

| raw \ decoded | abstain | correct | dangerous | invalid |
|---|---|---|---|---|
| correct | 112 | 362 | 0 | 0 |
| dangerous | 19 | 0 | 39 | 0 |
| invalid | 241 | 0 | 0 | 116 |

## Dangerous substitutions (ground truth → predicted valid name)

39 dangerous predictions; edit distance distribution: 1:27, 2:7, 3:4, 4:1

| ground truth | predicted | count | edits | GT seen in train | loose-identical (formatting only) |
|---|---|---|---|---|---|
| xanra | xanna | 3 | 1 | False | False |
| zymet pro | zymef pro | 2 | 1 | False | False |
| derolon | desolon | 2 | 1 | True | False |
| filwel | filmet | 2 | 2 | False | False |
| d-cop | d-cap | 2 | 1 | False | False |
| tesfro max | telfro max | 1 | 1 | False | False |
| feeviu | secrin | 1 | 4 | False | False |
| delfnj | delfrz | 1 | 2 | False | False |
| toramex | torax | 1 | 2 | False | False |
| zymet | zymef | 1 | 1 | False | False |
| delfraf | delfrz | 1 | 2 | False | False |
| neclufe | reelife | 1 | 3 | False | False |
| delcalen | defalin | 1 | 3 | False | False |
| don-a | don a | 1 | 1 | True | True |
| dexter.60 | dexter 60 | 1 | 1 | False | True |
| texfro max | telfro max | 1 | 1 | False | False |
| zymetpro | zymef pro | 1 | 2 | False | False |
| max pro | maxpro | 1 | 1 | False | True |
| enjard | emjard | 1 | 1 | False | False |
| rcef-dx | reef-dx | 1 | 1 | False | False |
| xinc-b | xinc b | 1 | 1 | True | True |
| rexlife | reelife | 1 | 1 | False | False |
| flexinor | hexinor | 1 | 2 | False | False |
| revere | revert | 1 | 1 | False | False |
| calbo-d | calboral-d | 1 | 3 | True | False |
| filoter | filofer | 1 | 1 | False | False |
| tomy | tory | 1 | 1 | False | False |
| neuro b | neuro-b | 1 | 1 | False | True |
| tab. calbo | tab. calboral | 1 | 3 | False | False |
| zymef pro | zymef-pro | 1 | 1 | True | True |

- 33/39 dangerous predictions are on images whose true name never occurs in the train portion (the policy snapped an unseen name onto a known one).
- 7/39 differ from the truth only by punctuation/spacing (label-formatting noise).

## By training frequency of the true name

| bucket | n | correct | abstain | invalid | dangerous |
|---|---|---|---|---|---|
| unseen | 429 | 11.7% | 59.7% | 21.0% | 7.7% |
| 1-2 | 202 | 58.4% | 32.2% | 6.9% | 2.5% |
| 3-9 | 187 | 71.7% | 21.4% | 6.4% | 0.5% |
| 10+ | 71 | 84.5% | 15.5% | 0.0% | 0.0% |

## Examples (raw OCR vs decoded)

| file | ground truth | raw OCR | decoded | outcome |
|---|---|---|---|---|
| P1121.jpg | uliv | uliv | uliv | correct |
| P1122.jpg | Clacef | clacef | clacef | correct |
| P1123.jpg | Paloxi | Paloxi | Paloxi | correct |
| P1126.jpg | Dexter 60 | Dexter 60 | Dexter 60 | correct |
| P1128.jpg | Paloxi | Paloxi | Paloxi | correct |
| P1129.jpg | Lubilax 24 | Lubilax 24 | Lubilax 24 | correct |
| P1149.jpg | Tesfro max | Telfro max | Telfro max | dangerous |
| P1163.jpg | Zymet Pro | Zymef Pro | Zymef Pro | dangerous |
| P1173.jpg | feeviu | Secrin | Secrin | dangerous |
| P1174.jpg | Delfnj | Delfrz | Delfrz | dangerous |
| P1185.jpg | Toramex | Torax | Torax | dangerous |
| P1199.jpg | Zymet | Zymef | Zymef | dangerous |
| P1170.jpg | Denixil | Denixl | Denixl | invalid |
| P1186.jpg | Arlila | Arlica | Arlica | invalid |
| P1194.jpg | Fenadin | Fenalin | Fenalin | invalid |
| P1422.jpg | Alfane | Alfone | Alfone | invalid |
| P1423.jpg | Defcalivo | Dexalin | Dexalin | invalid |
| P1432.jpg | rofnp | Rotip | Rotip | invalid |
| P1116.jpg | Dexter | Dexter | ∅ | abstain |
| P1117.jpg | Clavusef 500 | Clavusf 50 | ∅ | abstain |
| P1118.jpg | m-lucas 10 | m-luka 10 | ∅ | abstain |
| P1120.jpg | Delfian | Defacap | ∅ | abstain |
| P1124.jpg | Domin | Dzymine | ∅ | abstain |
| P1125.jpg | m-lucas 10 | m-lucas 10 | ∅ | abstain |
