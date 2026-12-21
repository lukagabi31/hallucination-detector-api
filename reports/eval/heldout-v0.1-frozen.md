# Held-out results as first measured (v0.1, frozen)

This is the first and only run on the test set before any change was made after looking at it. Two bugs it
exposed were fixed afterwards ("one of" read as the number 1, and mixed-case names like "aptX" not treated as
names); see docs/methodology.md. The current numbers are in results.md.

## dev

| detector | threshold | sentences | precision | recall | F1 | accuracy | 3-way acc. | ms / case |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| heuristic | 0.45 | 42 | 0.95 | 0.95 | 0.95 | 0.95 | 0.91 | 1.4 |
| overlap | 0.80 | 42 | 0.74 | 0.85 | 0.79 | 0.79 | 0.52 | 0.8 |

Correct hallucinated/supported decisions by sentence type:

| type | heuristic | overlap |
|---|---:|---:|
| antonym | 1/1 | 1/1 |
| entity | 4/4 | 3/4 |
| fabrication | 3/3 | 3/3 |
| negation | 3/3 | 2/3 |
| number | 8/8 | 7/8 |
| paraphrase | 7/8 | 3/8 |
| swap | 0/1 | 1/1 |
| verbatim | 14/14 | 13/14 |

| language | heuristic | overlap |
|---|---:|---:|
| en | 34/36 | 28/36 |
| ka | 6/6 | 5/6 |

<details><summary>heuristic: 2 mistakes</summary>

| case | sentence | gold | predicted | why |
|---|---|---|---|---|
| photosynthesis | It happens mostly in the chloroplasts. | supported | unsupported | only 33% of the claim's key words are in the sources |
| photosynthesis | Plants release carbon dioxide during photosynthesis. | contradicted | supported | - |

</details>

<details><summary>overlap: 9 mistakes</summary>

| case | sentence | gold | predicted | why |
|---|---|---|---|---|
| guesthouse-faq | Check-in starts at 2 pm. | supported | unsupported | only 67% of the claim's key words are in the sources |
| refund-policy | Customers in the US also get free return shipping. | contradicted | supported | - |
| battle-of-didgori | The Battle of Didgori took place in 1121. | supported | unsupported | only 60% of the claim's key words are in the sources |
| battle-of-didgori | After the victory, Georgia took back Tbilisi in 1122. | supported | unsupported | only 55% of the claim's key words are in the sources |
| orders-api-docs | If you go over the limit, the API returns status 429. | supported | unsupported | only 52% of the claim's key words are in the sources |
| orders-api-docs | The maximum page size is 100 items. | contradicted | supported | - |
| photosynthesis | Photosynthesis turns light energy into chemical energy. | supported | unsupported | only 79% of the claim's key words are in the sources |
| photosynthesis | It happens mostly in the chloroplasts. | supported | unsupported | only 33% of the claim's key words are in the sources |
| guesthouse-ka | შინაური ცხოველები დაშვებულია. | contradicted | supported | - |

</details>

## test

| detector | threshold | sentences | precision | recall | F1 | accuracy | 3-way acc. | ms / case |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| heuristic | 0.45 | 47 | 0.89 | 0.73 | 0.80 | 0.83 | 0.74 | 1.0 |
| overlap | 0.80 | 47 | 0.70 | 0.73 | 0.71 | 0.72 | 0.49 | 0.6 |

Correct hallucinated/supported decisions by sentence type:

| type | heuristic | overlap |
|---|---:|---:|
| entity | 3/4 | 4/4 |
| fabrication | 3/3 | 3/3 |
| negation | 1/1 | 0/1 |
| number | 8/9 | 8/9 |
| paraphrase | 13/15 | 9/15 |
| swap | 1/5 | 1/5 |
| verbatim | 10/10 | 9/10 |

| language | heuristic | overlap |
|---|---:|---:|
| en | 30/37 | 27/37 |
| ka | 9/10 | 7/10 |

<details><summary>heuristic: 8 mistakes</summary>

| case | sentence | gold | predicted | why |
|---|---|---|---|---|
| headphones-spec | With noise cancelling on, the battery lasts 30 hours. | contradicted | supported | - |
| headphones-spec | They support the aptX codec. | unsupported | supported | - |
| startup-news | Nino Beridze is one of the founders. | supported | contradicted | number conflict: claim says 1, source says 2023 |
| train-timetable | Tickets can only be bought at the station. | contradicted | supported | - |
| support-sla | You can call support Monday to Friday, 9 am to 5 pm. | supported | unsupported | names not in sources: Monday, Friday |
| support-sla | Free customers also get a dedicated account manager. | contradicted | supported | - |
| delivery-policy-ka | მიწოდება რეგიონებშიც უფასოა. | contradicted | supported | - |
| supply-agreement | Only the buyer may terminate the agreement. | contradicted | supported | - |

</details>

<details><summary>overlap: 13 mistakes</summary>

| case | sentence | gold | predicted | why |
|---|---|---|---|---|
| art-museum | Flash photography is allowed in all halls. | contradicted | supported | - |
| headphones-spec | With noise cancelling on, the battery lasts 30 hours. | contradicted | supported | - |
| headphones-spec | The headphones are water resistant. | contradicted | supported | - |
| headphones-spec | They use Bluetooth 5.3. | supported | unsupported | only 67% of the claim's key words are in the sources |
| startup-news | Nino Beridze is one of the founders. | supported | unsupported | only 75% of the claim's key words are in the sources |
| train-timetable | Tickets can only be bought at the station. | contradicted | supported | - |
| support-sla | Emails get a reply within a working day. | supported | unsupported | only 60% of the claim's key words are in the sources |
| support-sla | You can call support Monday to Friday, 9 am to 5 pm. | supported | unsupported | only 47% of the claim's key words are in the sources |
| support-sla | Premium customers have their own account manager. | supported | unsupported | only 80% of the claim's key words are in the sources |
| queen-tamar-ka | „ვეფხისტყაოსანი“ შოთა რუსთაველმა დაწერა. | supported | unsupported | only 75% of the claim's key words are in the sources |
| queen-tamar-ka | თამარის მეფობას საქართველოს ოქროს ხანას უწოდებენ. | supported | unsupported | only 62% of the claim's key words are in the sources |
| delivery-policy-ka | მიწოდება რეგიონებშიც უფასოა. | contradicted | supported | - |
| supply-agreement | Only the buyer may terminate the agreement. | contradicted | supported | - |

</details>
