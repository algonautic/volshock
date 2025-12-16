# IV Shock Generator Specification

## Overview

This document specifies the requirements for generating implied volatility (IV) shocks from historical vol surface data. The system calculates scenario-based shocks across moneyness and tenor dimensions for use in market risk scenario analysis.

## Scope

Generate absolute or relative IV shocks by comparing vol surfaces between two historical dates defined by scenario reference data.

---

## Input Files

### Reference Data (ref_data)

Defines the scenario date pairs for shock calculation.

| Column | Type | Description |
|--------|------|-------------|
| scenario_num | Integer | Unique scenario identifier |
| from_date | Date | Start date for vol observation |
| to_date | Date | End date for vol observation |

**Example:**

```csv
scenario_num,from_date,to_date
1,2024-01-02,2024-01-03
2,2024-01-03,2024-01-04
```

### Vol Surface Data (in_file)

Historical implied volatility surface data.

| Column | Type | Description |
|--------|------|-------------|
| as_of_date | Date | Observation/calculation date |
| ts_date | Date | Time series date (historical date of the vol surface) |
| rf_id | String | Risk factor identifier |
| moneyness | Float | Moneyness level (e.g., 80, 90, 100, 110, 120) |
| maturity_days | Integer | Days to maturity (precise lookup key) |
| tenor | String | Option tenor bucket label (e.g., 1M, 3M, 6M, 1Y) |
| implied_vol | Float | Implied volatility (decimal, e.g., 0.20 for 20%) |

**Note:** `maturity_days` is the precise key used for vol lookups. `tenor` is a human-readable bucket label preserved in output.

**Example:**

```csv
as_of_date,ts_date,rf_id,moneyness,maturity_days,tenor,implied_vol
2024-01-05,2024-01-02,SPX,80,30,1M,0.25
2024-01-05,2024-01-02,SPX,100,30,1M,0.20
2024-01-05,2024-01-02,SPX,100,90,3M,0.19
2024-01-05,2024-01-03,SPX,80,30,1M,0.27
2024-01-05,2024-01-03,SPX,100,30,1M,0.21
2024-01-05,2024-01-03,SPX,100,90,3M,0.20
```

---

## Output File

### Shock Output (out_file)

Generated IV shocks per scenario, risk factor, and surface point.

| Column | Type | Description |
|--------|------|-------------|
| scenario_num | Integer | Scenario identifier (from ref_data) |
| rf_id | String | Risk factor identifier |
| moneyness | Float | Moneyness level |
| tenor | String | Option tenor bucket label |
| shock | Float | Calculated shock value |

**Example:**

```csv
scenario_num,rf_id,moneyness,tenor,shock
1,SPX,80,1M,0.02
1,SPX,100,1M,0.01
1,SPX,100,3M,0.01
2,SPX,80,1M,-0.01
```

---

## Calculation Methodology

### Shock Types

#### Absolute Shock

$$\text{shock} = \sigma_{\text{to}} - \sigma_{\text{from}}$$

where:
- $\sigma_{\text{to}}$ = implied vol at `to_date`
- $\sigma_{\text{from}}$ = implied vol at `from_date`

**Result interpretation:** Direct change in volatility (e.g., +0.02 = 2 percentage points increase)

#### Relative Shock

$$\text{shock} = \frac{\sigma_{\text{to}} - \sigma_{\text{from}}}{\sigma_{\text{from}}}$$

**Result interpretation:** Proportional change in volatility (e.g., +0.10 = 10% increase)

### Vol Retrieval

```
get_vol(ts_date, rf_id, moneyness, maturity_days) → implied_vol
```

Retrieves the implied volatility for a specific surface point identified by:
- Time series date
- Risk factor ID
- Moneyness
- Maturity days (precise lookup)

---

## Process Flow

### Function Signature

```python
gen_iv_shocks(
    as_of_date: date,
    rf_id_list: Sequence[str],
    ref_data: DataFrame,
    in_file: DataFrame,
    shock_type: ShockType,
    chunk_size: int = 50_000,
) -> DataFrame
```

### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| as_of_date | Date | Observation date for the analysis |
| rf_id_list | List[String] | List of risk factor IDs to process |
| ref_data | DataFrame | Scenario reference data |
| in_file | DataFrame | Input vol surface data |
| shock_type | Enum | "absolute" or "relative" |
| chunk_size | Integer | Grid points per processing chunk (memory control) |

### Processing Steps

1. **Load Data**
   - Parse ref_data CSV
   - Parse in_file CSV
   - Filter vol data to specified rf_id_list

2. **Create Index**
   - Build MultiIndex on (ts_date, rf_id, moneyness, maturity_days) for O(1) lookups

3. **Identify Grid Points**
   - Extract unique (rf_id, moneyness, maturity_days, tenor) combinations from vol data

4. **Process in Chunks** (for memory efficiency)
   - For each chunk of grid points:
     - Cross-join with scenarios
     - Vectorized lookup of vol_from and vol_to
     - Vectorized shock calculation
     - Append results

5. **Output**
   - Return concatenated results DataFrame

### Pseudocode

```
FUNCTION gen_iv_shocks(as_of_date, rf_id_list, ref_data, in_file, shock_type, chunk_size):

    vol_data ← FILTER in_file WHERE rf_id IN rf_id_list

    # Create indexed lookup for O(1) access
    vol_lookup ← INDEX vol_data BY (ts_date, rf_id, moneyness, maturity_days)

    grid_points ← UNIQUE(vol_data[rf_id, moneyness, maturity_days, tenor])

    results ← EMPTY LIST

    FOR EACH chunk IN SPLIT(grid_points, chunk_size):
        # Cross-join chunk with all scenarios
        cross ← CROSS_JOIN(chunk, ref_data)

        # Vectorized lookups
        cross.vol_from ← LOOKUP(vol_lookup, cross.from_date, cross.rf_id, cross.moneyness, cross.maturity_days)
        cross.vol_to ← LOOKUP(vol_lookup, cross.to_date, cross.rf_id, cross.moneyness, cross.maturity_days)

        # Filter valid rows
        valid ← cross WHERE vol_from IS NOT NULL AND vol_to IS NOT NULL

        # Vectorized shock calculation
        IF shock_type = "absolute":
            valid.shock ← valid.vol_to - valid.vol_from
        ELSE IF shock_type = "relative":
            valid.shock ← (valid.vol_to - valid.vol_from) / valid.vol_from

        APPEND valid[scenario_num, rf_id, moneyness, tenor, shock] TO results

    RETURN CONCAT(results)
```

---

## Streaming Mode for Large Files

For input files exceeding available memory (e.g., 20 years of history, 100GB+), use streaming mode.

### Function Signature

```python
gen_iv_shocks_streaming(
    as_of_date: date,
    rf_id_list: Sequence[str],
    ref_data: DataFrame,
    in_file_path: Path,
    shock_type: ShockType,
    file_chunk_size: int = 500_000,
    rf_id_batch_size: int = 5,
) -> DataFrame
```

### Additional Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| in_file_path | Path | Path to input CSV (not loaded into memory) |
| file_chunk_size | Integer | Rows to read per file chunk |
| rf_id_batch_size | Integer | Number of rf_ids to process per pass |

### Processing Strategy

1. **Batch rf_ids** - Process rf_ids in batches (e.g., 5 at a time)
2. **Stream file** - For each batch, stream through entire CSV file
3. **Filter on read** - Keep only rows matching current rf_id batch
4. **Process batch** - Apply standard gen_iv_shocks to accumulated data
5. **Free memory** - Release batch data before next batch

### Memory Budget

With `rf_id_batch_size=5`:
- 5 rf_ids × 600 grid points × 5,000 dates = 15M rows
- ~1.5GB per batch
- Peak memory: ~1.8GB

### CLI Usage

```bash
python iv_shock_generator.py \
  --as-of-date 2024-01-05 \
  --rf-ids SPX,NDX,... \
  --ref-data scenarios.csv \
  --in-file vol_surface.csv \
  --out-file shocks.csv \
  --shock-type absolute \
  --streaming \
  --rf-id-batch-size 5
```

---

## Error Handling

| Condition | Behavior |
|-----------|----------|
| Missing vol point (from_date) | Skip grid point, no output record |
| Missing vol point (to_date) | Skip grid point, no output record |
| Division by zero (relative shock) | Return 0.0 |
| Invalid rf_id | Skip, not included in output |
| Date not found in vol data | Skip scenario for affected points |
| Duplicate vol entries | Use first occurrence |

---

## Constraints and Assumptions

1. **Data Completeness:** Vol surface data must contain entries for both from_date and to_date for a shock to be calculated
2. **Grid Consistency:** Moneyness, maturity_days, and tenor grid points are derived from the input data; no interpolation is performed
3. **Date Matching:** Exact date matching is required; no business day adjustment is applied
4. **Vol Units:** Implied volatility values are assumed to be in decimal form (0.20 = 20%)
5. **Idempotency:** Running the same inputs produces identical outputs
6. **Lookup Precision:** `maturity_days` is used for precise vol lookups; `tenor` is a display label only

---

## Performance Characteristics

### Standard Mode (in-memory)

| Scale | Complexity | Expected Time |
|-------|------------|---------------|
| 300K grid points × 10 scenarios | O(N + S×G) | ~2 seconds |
| 300K grid points × 100 scenarios | O(N + S×G) | ~10 seconds |

### Streaming Mode (large files)

| Scale | File Passes | Expected Time |
|-------|-------------|---------------|
| 500 rf_ids, batch_size=5 | 100 passes | Minutes to hours |
| 500 rf_ids, batch_size=10 | 50 passes | Faster, more memory |

### Memory Usage

| Mode | Peak Memory |
|------|-------------|
| Standard (300K grid points) | ~1.5GB |
| Streaming (batch_size=5) | ~1.8GB |
| Streaming (batch_size=10) | ~3GB |

---
