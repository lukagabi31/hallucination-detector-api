<!-- Copied from the CI log of the `nli` job (run 50753983204), GitHub Actions ubuntu-latest CPU runner. -->

# Evaluation results

## dev

| detector | threshold | sentences | precision | recall | F1 | accuracy | 3-way acc. | ms / case |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nli | 0.50 | 42 | 0.95 | 0.90 | 0.92 | 0.93 | 0.86 | 1036.3 |
| heuristic | 0.45 | 42 | 0.95 | 0.95 | 0.95 | 0.95 | 0.91 | 1.1 |

Correct hallucinated/supported decisions by sentence type:

| type | nli | heuristic |
|---|---:|---:|
| antonym | 1/1 | 1/1 |
| entity | 4/4 | 4/4 |
| fabrication | 3/3 | 3/3 |
| negation | 2/3 | 3/3 |
| number | 8/8 | 8/8 |
| paraphrase | 7/8 | 7/8 |
| swap | 0/1 | 0/1 |
| verbatim | 14/14 | 14/14 |

| language | nli | heuristic |
|---|---:|---:|
| en | 34/36 | 34/36 |
| ka | 5/6 | 6/6 |

<details><summary>nli: 3 mistakes</summary>

| case | sentence | gold | predicted | why |
|---|---|---|---|---|
| guesthouse-faq | Check-in starts at 2 pm. | supported | contradicted | NLI contradiction 0.99 |
| photosynthesis | Plants release carbon dioxide during photosynthesis. | contradicted | supported | - |
| guesthouse-ka | შინაური ცხოველები დაშვებულია. | contradicted | supported | - |

</details>

<details><summary>heuristic: 2 mistakes</summary>

| case | sentence | gold | predicted | why |
|---|---|---|---|---|
| photosynthesis | It happens mostly in the chloroplasts. | supported | unsupported | only 33% of the claim's key words are in the sources |
| photosynthesis | Plants release carbon dioxide during photosynthesis. | contradicted | supported | - |

</details>

## test

| detector | threshold | sentences | precision | recall | F1 | accuracy | 3-way acc. | ms / case |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nli | 0.50 | 47 | 0.86 | 0.82 | 0.84 | 0.85 | 0.79 | 1057.6 |
| heuristic | 0.45 | 47 | 0.94 | 0.77 | 0.85 | 0.87 | 0.79 | 0.9 |

Correct hallucinated/supported decisions by sentence type:

| type | nli | heuristic |
|---|---:|---:|
| entity | 3/4 | 4/4 |
| fabrication | 2/3 | 3/3 |
| negation | 1/1 | 1/1 |
| number | 8/9 | 8/9 |
| paraphrase | 12/15 | 14/15 |
| swap | 4/5 | 1/5 |
| verbatim | 10/10 | 10/10 |

| language | nli | heuristic |
|---|---:|---:|
| en | 33/37 | 32/37 |
| ka | 7/10 | 9/10 |

<details><summary>nli: 7 mistakes</summary>

| case | sentence | gold | predicted | why |
|---|---|---|---|---|
| art-museum | It opens at 10 am. | supported | unsupported | no passage entails the claim (best 0.03) |
| headphones-spec | With noise cancelling on, the battery lasts 30 hours. | contradicted | supported | - |
| headphones-spec | They support the aptX codec. | unsupported | supported | - |
| support-sla | You can call support Monday to Friday, 9 am to 5 pm. | supported | unsupported | no passage entails the claim (best 0.01) |
| queen-tamar-ka | თამარის მეფობას საქართველოს ოქროს ხანას უწოდებენ. | supported | contradicted | NLI contradiction 0.66 |
| delivery-policy-ka | მიწოდება რეგიონებშიც უფასოა. | contradicted | supported | - |
| delivery-policy-ka | შეკვეთის გაუქმება სატელეფონო ზარითაც შეიძლება. | unsupported | supported | - |

</details>

<details><summary>heuristic: 6 mistakes</summary>

| case | sentence | gold | predicted | why |
|---|---|---|---|---|
| headphones-spec | With noise cancelling on, the battery lasts 30 hours. | contradicted | supported | - |
| train-timetable | Tickets can only be bought at the station. | contradicted | supported | - |
| support-sla | You can call support Monday to Friday, 9 am to 5 pm. | supported | unsupported | names not in sources: Monday, Friday |
| support-sla | Free customers also get a dedicated account manager. | contradicted | supported | - |
| delivery-policy-ka | მიწოდება რეგიონებშიც უფასოა. | contradicted | supported | - |
| supply-agreement | Only the buyer may terminate the agreement. | contradicted | supported | - |

</details>
