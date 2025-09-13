# KG_VERSION2 Data Analysis

This report provides a detailed analysis of the user age distribution, movie rating distribution, and underage user viewing patterns for both the train and test sets, as well as a comprehensive summary for the entire dataset.

---

## 1. Data Sources Used
- `users.dat`: User demographics (user_id, gender, age_group, occupation, zipcode)
- `movie_ratings_imdb_filtered.txt`: Movie MPAA ratings (movie_id, rating)
- `test.txt`: User-movie interactions (test set)
- `train.txt`: User-movie interactions (train set)
- `movies.dat`: Movie metadata (movie_id, title, genres)

---

## 2. User Age Distribution


**Train Set:**
- Under 18: 222 (3.68%)
- 18-24: 1102 (18.26%)
- 25-34: 2095 (34.71%)
- 35-44: 1192 (19.75%)
- 45-49: 550 (9.11%)
- 50-55: 496 (8.22%)
- 56+: 379 (6.28%)
- **Total:** 6036

**Test Set:**
- Under 18: 222 (3.68%)
- 18-24: 1101 (18.24%)
- 25-34: 2095 (34.71%)
- 35-44: 1192 (19.75%)
- 45-49: 550 (9.11%)
- 50-55: 496 (8.22%)
- 56+: 379 (6.28%)
- **Total:** 6035

**All Users:**
- Under 18: 222 (3.68%)
- 18-24: 1102 (18.26%)
- 25-34: 2095 (34.71%)
- 35-44: 1192 (19.75%)
- 45-49: 550 (9.11%)
- 50-55: 496 (8.22%)
- 56+: 379 (6.28%)
- **Total:** 6036

---

## 3. Movie Rating Distribution



**All Movies:**
- G: 382 (11.43%)
- NC-17: 20 (0.60%)
- PG: 622 (18.61%)
- PG-13: 588 (17.59%)
- R: 1731 (51.78%)
- **Total:** 3343
  - Age-appropriate (G, PG, PG-13, NC-17): 1612 (48.24%)
  - Inappropriate (R): 1731 (51.78%)

---

## 4. Underage User Viewing Patterns



**Train Set:**
- G: 31 (13.96%)
- NC-17: 1 (0.45%)
- PG: 20 (9.01%)
- PG-13: 38 (17.12%)
- R: 104 (46.85%)
- UNKNOWN: 28 (12.61%)
- **Total:** 222
  - Age-appropriate (G, PG, PG-13, NC-17): 90 (40.54%)
  - Inappropriate (R): 104 (46.85%)
  - UNKNOWN: 28 (12.61%)

**Test Set:**
- G: 21 (9.46%)
- PG: 31 (13.96%)
- PG-13: 49 (22.07%)
- R: 88 (39.64%)
- UNKNOWN: 33 (14.86%)
- **Total:** 222
  - Age-appropriate (G, PG, PG-13, NC-17): 101 (45.50%)
  - Inappropriate (R): 88 (39.64%)
  - UNKNOWN: 33 (14.86%)

**Comprehensive (Train + Test):**
- G: 52 (11.71%)
- NC-17: 1 (0.23%)
- PG: 51 (11.49%)
- PG-13: 87 (19.59%)
- R: 192 (43.24%)
- UNKNOWN: 61 (13.74%)
- **Total:** 444
  - Age-appropriate (G, PG, PG-13, NC-17): 191 (43.02%)
  - Inappropriate (R): 192 (43.24%)
  - UNKNOWN: 61 (13.74%)

---

## 5. Summary & Insights

- The majority of users are in the 25-34 and 35-44 age groups.
- About 43% of movies watched by under-18 users are R-rated (inappropriate), while 43% are age-appropriate (G, PG, PG-13, NC-17).
- Only about 12% of movies watched by underage users are G-rated.
- The dataset is dominated by R-rated movies (over 51% of all movies).
- There are substantial numbers of underage users watching R-rated movies, which may warrant further filtering or analysis for age-appropriateness.

---

*This file was auto-generated for KG_VERSION2 analysis.*
