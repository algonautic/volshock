"""
Comprehensive tests for IV Shock Generator.
"""

from __future__ import annotations

import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from iv_shock_generator import (
    GridPoint,
    ShockResult,
    ShockType,
    calculate_shock,
    gen_iv_shocks,
    gen_iv_shocks_from_files,
    get_vol,
    load_ref_data,
    load_vol_data,
    main,
    parse_args,
)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_vol_data() -> pd.DataFrame:
    """Create sample vol surface data for testing."""
    return pd.DataFrame(
        {
            "as_of_date": pd.to_datetime(["2024-01-05"] * 12),
            "ts_date": pd.to_datetime(
                [
                    "2024-01-02",
                    "2024-01-02",
                    "2024-01-02",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-03",
                    "2024-01-03",
                    "2024-01-03",
                    "2024-01-04",
                    "2024-01-04",
                    "2024-01-04",
                    "2024-01-04",
                ]
            ),
            "rf_id": ["SPX", "SPX", "NDX", "NDX"] * 3,
            "moneyness": [100.0, 80.0, 100.0, 80.0] * 3,
            "maturity_days": [30, 30, 30, 30] * 3,
            "tenor": ["1M", "1M", "1M", "1M"] * 3,
            "implied_vol": [
                0.20,
                0.25,
                0.22,
                0.27,  # 2024-01-02
                0.21,
                0.27,
                0.24,
                0.29,  # 2024-01-03
                0.19,
                0.24,
                0.23,
                0.28,  # 2024-01-04
            ],
        }
    )


@pytest.fixture
def sample_ref_data() -> pd.DataFrame:
    """Create sample reference data for testing."""
    return pd.DataFrame(
        {
            "scenario_num": [1, 2, 3],
            "from_date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-02"]),
            "to_date": pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-04"]),
        }
    )


@pytest.fixture
def temp_dir():
    """Create a temporary directory for file-based tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


# =============================================================================
# Unit Tests: Data Models
# =============================================================================


class TestDataModels:
    """Tests for data model classes."""

    def test_shock_type_enum_values(self):
        """Test ShockType enum has correct values."""
        assert ShockType.ABSOLUTE.value == "absolute"
        assert ShockType.RELATIVE.value == "relative"

    def test_shock_type_from_string(self):
        """Test ShockType can be created from string."""
        assert ShockType("absolute") == ShockType.ABSOLUTE
        assert ShockType("relative") == ShockType.RELATIVE

    def test_shock_type_invalid_raises(self):
        """Test invalid ShockType raises ValueError."""
        with pytest.raises(ValueError):
            ShockType("invalid")

    def test_grid_point_creation(self):
        """Test GridPoint dataclass creation."""
        gp = GridPoint(rf_id="SPX", moneyness=100.0, maturity_days=30, tenor="1M")
        assert gp.rf_id == "SPX"
        assert gp.moneyness == 100.0
        assert gp.maturity_days == 30
        assert gp.tenor == "1M"

    def test_grid_point_immutable(self):
        """Test GridPoint is immutable (frozen)."""
        gp = GridPoint(rf_id="SPX", moneyness=100.0, maturity_days=30, tenor="1M")
        with pytest.raises(Exception):  # FrozenInstanceError
            gp.rf_id = "NDX"

    def test_grid_point_hashable(self):
        """Test GridPoint can be used in sets/dicts."""
        gp1 = GridPoint(rf_id="SPX", moneyness=100.0, maturity_days=30, tenor="1M")
        gp2 = GridPoint(rf_id="SPX", moneyness=100.0, maturity_days=30, tenor="1M")
        gp3 = GridPoint(rf_id="NDX", moneyness=100.0, maturity_days=30, tenor="1M")

        assert gp1 == gp2
        assert gp1 != gp3
        assert len({gp1, gp2, gp3}) == 2

    def test_grid_point_different_maturity_days(self):
        """Test GridPoints with different maturity_days are distinct."""
        gp1 = GridPoint(rf_id="SPX", moneyness=100.0, maturity_days=30, tenor="1M")
        gp2 = GridPoint(rf_id="SPX", moneyness=100.0, maturity_days=31, tenor="1M")

        assert gp1 != gp2
        assert len({gp1, gp2}) == 2

    def test_shock_result_creation(self):
        """Test ShockResult dataclass creation."""
        sr = ShockResult(
            scenario_num=1, rf_id="SPX", moneyness=100.0, tenor="1M", shock=0.02
        )
        assert sr.scenario_num == 1
        assert sr.rf_id == "SPX"
        assert sr.moneyness == 100.0
        assert sr.tenor == "1M"
        assert sr.shock == 0.02


# =============================================================================
# Unit Tests: get_vol function
# =============================================================================


class TestGetVol:
    """Tests for the get_vol function."""

    def test_get_vol_returns_correct_value(self, sample_vol_data):
        """Test get_vol returns correct implied vol for existing point."""
        result = get_vol(
            sample_vol_data,
            ts_date=date(2024, 1, 2),
            rf_id="SPX",
            moneyness=100.0,
            maturity_days=30,
        )
        assert result == 0.20

    def test_get_vol_different_date(self, sample_vol_data):
        """Test get_vol returns correct value for different date."""
        result = get_vol(
            sample_vol_data,
            ts_date=date(2024, 1, 3),
            rf_id="SPX",
            moneyness=100.0,
            maturity_days=30,
        )
        assert result == 0.21

    def test_get_vol_different_rf_id(self, sample_vol_data):
        """Test get_vol returns correct value for different rf_id."""
        result = get_vol(
            sample_vol_data,
            ts_date=date(2024, 1, 2),
            rf_id="NDX",
            moneyness=100.0,
            maturity_days=30,
        )
        assert result == 0.22

    def test_get_vol_different_moneyness(self, sample_vol_data):
        """Test get_vol returns correct value for different moneyness."""
        result = get_vol(
            sample_vol_data,
            ts_date=date(2024, 1, 2),
            rf_id="SPX",
            moneyness=80.0,
            maturity_days=30,
        )
        assert result == 0.25

    def test_get_vol_missing_date_returns_none(self, sample_vol_data):
        """Test get_vol returns None for non-existent date."""
        result = get_vol(
            sample_vol_data,
            ts_date=date(2024, 1, 10),  # Date not in data
            rf_id="SPX",
            moneyness=100.0,
            maturity_days=30,
        )
        assert result is None

    def test_get_vol_missing_rf_id_returns_none(self, sample_vol_data):
        """Test get_vol returns None for non-existent rf_id."""
        result = get_vol(
            sample_vol_data,
            ts_date=date(2024, 1, 2),
            rf_id="INVALID",
            moneyness=100.0,
            maturity_days=30,
        )
        assert result is None

    def test_get_vol_missing_moneyness_returns_none(self, sample_vol_data):
        """Test get_vol returns None for non-existent moneyness."""
        result = get_vol(
            sample_vol_data,
            ts_date=date(2024, 1, 2),
            rf_id="SPX",
            moneyness=999.0,  # Moneyness not in data
            maturity_days=30,
        )
        assert result is None

    def test_get_vol_missing_maturity_days_returns_none(self, sample_vol_data):
        """Test get_vol returns None for non-existent maturity_days."""
        result = get_vol(
            sample_vol_data,
            ts_date=date(2024, 1, 2),
            rf_id="SPX",
            moneyness=100.0,
            maturity_days=999,  # Maturity days not in data
        )
        assert result is None

    def test_get_vol_empty_dataframe(self):
        """Test get_vol with empty DataFrame returns None."""
        empty_df = pd.DataFrame(
            columns=["as_of_date", "ts_date", "rf_id", "moneyness", "maturity_days", "tenor", "implied_vol"]
        )
        result = get_vol(
            empty_df, ts_date=date(2024, 1, 2), rf_id="SPX", moneyness=100.0, maturity_days=30
        )
        assert result is None

    def test_get_vol_different_maturity_days(self):
        """Test get_vol correctly distinguishes by maturity_days."""
        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05", "2024-01-05"]),
                "ts_date": pd.to_datetime(["2024-01-02", "2024-01-02"]),
                "rf_id": ["SPX", "SPX"],
                "moneyness": [100.0, 100.0],
                "maturity_days": [30, 31],  # Different maturity days
                "tenor": ["1M", "1M"],
                "implied_vol": [0.20, 0.25],
            }
        )

        result_30 = get_vol(vol_data, date(2024, 1, 2), "SPX", 100.0, 30)
        result_31 = get_vol(vol_data, date(2024, 1, 2), "SPX", 100.0, 31)

        assert result_30 == 0.20
        assert result_31 == 0.25


# =============================================================================
# Unit Tests: calculate_shock function
# =============================================================================


class TestCalculateShock:
    """Tests for the calculate_shock function."""

    def test_absolute_shock_positive(self):
        """Test absolute shock calculation with increase."""
        result = calculate_shock(vol_from=0.20, vol_to=0.25, shock_type=ShockType.ABSOLUTE)
        assert result == pytest.approx(0.05)

    def test_absolute_shock_negative(self):
        """Test absolute shock calculation with decrease."""
        result = calculate_shock(vol_from=0.25, vol_to=0.20, shock_type=ShockType.ABSOLUTE)
        assert result == pytest.approx(-0.05)

    def test_absolute_shock_zero(self):
        """Test absolute shock calculation with no change."""
        result = calculate_shock(vol_from=0.20, vol_to=0.20, shock_type=ShockType.ABSOLUTE)
        assert result == pytest.approx(0.0)

    def test_relative_shock_positive(self):
        """Test relative shock calculation with increase."""
        result = calculate_shock(vol_from=0.20, vol_to=0.25, shock_type=ShockType.RELATIVE)
        # (0.25 - 0.20) / 0.20 = 0.25
        assert result == pytest.approx(0.25)

    def test_relative_shock_negative(self):
        """Test relative shock calculation with decrease."""
        result = calculate_shock(vol_from=0.25, vol_to=0.20, shock_type=ShockType.RELATIVE)
        # (0.20 - 0.25) / 0.25 = -0.20
        assert result == pytest.approx(-0.20)

    def test_relative_shock_zero_change(self):
        """Test relative shock calculation with no change."""
        result = calculate_shock(vol_from=0.20, vol_to=0.20, shock_type=ShockType.RELATIVE)
        assert result == pytest.approx(0.0)

    def test_relative_shock_division_by_zero(self):
        """Test relative shock returns 0.0 when vol_from is zero."""
        result = calculate_shock(vol_from=0.0, vol_to=0.25, shock_type=ShockType.RELATIVE)
        assert result == 0.0

    def test_absolute_shock_with_zero_vol_from(self):
        """Test absolute shock works fine with zero vol_from."""
        result = calculate_shock(vol_from=0.0, vol_to=0.25, shock_type=ShockType.ABSOLUTE)
        assert result == pytest.approx(0.25)

    def test_relative_shock_100_percent_increase(self):
        """Test relative shock for 100% increase (doubling)."""
        result = calculate_shock(vol_from=0.10, vol_to=0.20, shock_type=ShockType.RELATIVE)
        assert result == pytest.approx(1.0)

    def test_relative_shock_50_percent_decrease(self):
        """Test relative shock for 50% decrease."""
        result = calculate_shock(vol_from=0.20, vol_to=0.10, shock_type=ShockType.RELATIVE)
        assert result == pytest.approx(-0.5)


# =============================================================================
# Unit Tests: File Loading
# =============================================================================


class TestFileLoading:
    """Tests for file loading functions."""

    def test_load_ref_data(self, temp_dir):
        """Test loading reference data from CSV."""
        ref_file = temp_dir / "ref_data.csv"
        ref_file.write_text(
            "scenario_num,from_date,to_date\n" "1,2024-01-02,2024-01-03\n" "2,2024-01-03,2024-01-04\n"
        )

        result = load_ref_data(ref_file)

        assert len(result) == 2
        assert list(result.columns) == ["scenario_num", "from_date", "to_date"]
        assert result["scenario_num"].tolist() == [1, 2]

    def test_load_vol_data(self, temp_dir):
        """Test loading vol surface data from CSV."""
        vol_file = temp_dir / "vol_data.csv"
        vol_file.write_text(
            "as_of_date,ts_date,rf_id,moneyness,maturity_days,tenor,implied_vol\n"
            "2024-01-05,2024-01-02,SPX,100,30,1M,0.20\n"
            "2024-01-05,2024-01-02,SPX,80,30,1M,0.25\n"
        )

        result = load_vol_data(vol_file)

        assert len(result) == 2
        assert "implied_vol" in result.columns
        assert "maturity_days" in result.columns
        assert result["implied_vol"].tolist() == [0.20, 0.25]
        assert result["maturity_days"].tolist() == [30, 30]

    def test_load_ref_data_file_not_found(self, temp_dir):
        """Test loading non-existent ref data file raises error."""
        with pytest.raises(FileNotFoundError):
            load_ref_data(temp_dir / "nonexistent.csv")

    def test_load_vol_data_file_not_found(self, temp_dir):
        """Test loading non-existent vol data file raises error."""
        with pytest.raises(FileNotFoundError):
            load_vol_data(temp_dir / "nonexistent.csv")


# =============================================================================
# Integration Tests: gen_iv_shocks
# =============================================================================


class TestGenIvShocks:
    """Integration tests for gen_iv_shocks function."""

    def test_basic_absolute_shock_generation(self, sample_vol_data, sample_ref_data):
        """Test basic absolute shock generation."""
        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=sample_ref_data,
            in_file=sample_vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        assert len(result) > 0
        assert set(result.columns) == {"scenario_num", "rf_id", "moneyness", "tenor", "shock"}
        assert all(result["rf_id"] == "SPX")

    def test_basic_relative_shock_generation(self, sample_vol_data, sample_ref_data):
        """Test basic relative shock generation."""
        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=sample_ref_data,
            in_file=sample_vol_data,
            shock_type=ShockType.RELATIVE,
        )

        assert len(result) > 0
        assert "shock" in result.columns

    def test_multiple_rf_ids(self, sample_vol_data, sample_ref_data):
        """Test shock generation with multiple risk factors."""
        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX", "NDX"],
            ref_data=sample_ref_data,
            in_file=sample_vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        rf_ids_in_result = result["rf_id"].unique()
        assert "SPX" in rf_ids_in_result
        assert "NDX" in rf_ids_in_result

    def test_single_scenario(self, sample_vol_data):
        """Test shock generation with single scenario."""
        ref_data = pd.DataFrame(
            {
                "scenario_num": [1],
                "from_date": pd.to_datetime(["2024-01-02"]),
                "to_date": pd.to_datetime(["2024-01-03"]),
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=ref_data,
            in_file=sample_vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        assert all(result["scenario_num"] == 1)

    def test_all_scenarios_present(self, sample_vol_data, sample_ref_data):
        """Test all scenarios from ref_data are present in output."""
        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=sample_ref_data,
            in_file=sample_vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        scenarios_in_result = set(result["scenario_num"].unique())
        expected_scenarios = {1, 2, 3}
        assert scenarios_in_result == expected_scenarios

    def test_empty_rf_id_list(self, sample_vol_data, sample_ref_data):
        """Test with empty rf_id_list returns empty result."""
        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=[],
            ref_data=sample_ref_data,
            in_file=sample_vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        assert len(result) == 0

    def test_nonexistent_rf_id(self, sample_vol_data, sample_ref_data):
        """Test with non-existent rf_id returns empty result."""
        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["INVALID"],
            ref_data=sample_ref_data,
            in_file=sample_vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        assert len(result) == 0

    def test_correct_shock_values_scenario_1(self, sample_vol_data, sample_ref_data):
        """Test correct shock values for scenario 1 (2024-01-02 to 2024-01-03)."""
        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=sample_ref_data,
            in_file=sample_vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        # Filter for scenario 1, SPX, moneyness 100, tenor 1M
        scenario_1_atm = result[
            (result["scenario_num"] == 1)
            & (result["rf_id"] == "SPX")
            & (result["moneyness"] == 100.0)
            & (result["tenor"] == "1M")
        ]

        # vol_to (2024-01-03) = 0.21, vol_from (2024-01-02) = 0.20
        # absolute shock = 0.21 - 0.20 = 0.01
        assert len(scenario_1_atm) == 1
        assert scenario_1_atm["shock"].iloc[0] == pytest.approx(0.01)

    def test_correct_shock_values_scenario_2(self, sample_vol_data, sample_ref_data):
        """Test correct shock values for scenario 2 (2024-01-03 to 2024-01-04)."""
        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=sample_ref_data,
            in_file=sample_vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        # Filter for scenario 2, SPX, moneyness 100, tenor 1M
        scenario_2_atm = result[
            (result["scenario_num"] == 2)
            & (result["rf_id"] == "SPX")
            & (result["moneyness"] == 100.0)
            & (result["tenor"] == "1M")
        ]

        # vol_to (2024-01-04) = 0.19, vol_from (2024-01-03) = 0.21
        # absolute shock = 0.19 - 0.21 = -0.02
        assert len(scenario_2_atm) == 1
        assert scenario_2_atm["shock"].iloc[0] == pytest.approx(-0.02)

    def test_relative_shock_values(self, sample_vol_data, sample_ref_data):
        """Test correct relative shock values."""
        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=sample_ref_data,
            in_file=sample_vol_data,
            shock_type=ShockType.RELATIVE,
        )

        # Filter for scenario 1, SPX, moneyness 100, tenor 1M
        scenario_1_atm = result[
            (result["scenario_num"] == 1)
            & (result["rf_id"] == "SPX")
            & (result["moneyness"] == 100.0)
            & (result["tenor"] == "1M")
        ]

        # vol_to (2024-01-03) = 0.21, vol_from (2024-01-02) = 0.20
        # relative shock = (0.21 - 0.20) / 0.20 = 0.05
        assert scenario_1_atm["shock"].iloc[0] == pytest.approx(0.05)


# =============================================================================
# Edge Case Tests
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_missing_from_date_vol(self, sample_ref_data):
        """Test handling of missing vol data for from_date."""
        # Create vol data missing 2024-01-02
        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05", "2024-01-05"]),
                "ts_date": pd.to_datetime(["2024-01-03", "2024-01-04"]),
                "rf_id": ["SPX", "SPX"],
                "moneyness": [100.0, 100.0],
                "maturity_days": [30, 30],
                "tenor": ["1M", "1M"],
                "implied_vol": [0.21, 0.19],
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=sample_ref_data,
            in_file=vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        # Scenario 1 and 3 require 2024-01-02 which is missing
        # Only scenario 2 (2024-01-03 to 2024-01-04) should have data
        scenario_nums = result["scenario_num"].unique()
        assert 2 in scenario_nums
        assert 1 not in scenario_nums
        assert 3 not in scenario_nums

    def test_missing_to_date_vol(self, sample_ref_data):
        """Test handling of missing vol data for to_date."""
        # Create vol data missing 2024-01-04
        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05", "2024-01-05"]),
                "ts_date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "rf_id": ["SPX", "SPX"],
                "moneyness": [100.0, 100.0],
                "maturity_days": [30, 30],
                "tenor": ["1M", "1M"],
                "implied_vol": [0.20, 0.21],
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=sample_ref_data,
            in_file=vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        # Scenario 2 and 3 require 2024-01-04 which is missing
        # Only scenario 1 (2024-01-02 to 2024-01-03) should have data
        scenario_nums = result["scenario_num"].unique()
        assert 1 in scenario_nums
        assert 2 not in scenario_nums
        assert 3 not in scenario_nums

    def test_partial_grid_coverage(self):
        """Test handling of partial grid coverage across dates."""
        # Moneyness 80 only exists for 2024-01-02, not 2024-01-03
        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05"] * 3),
                "ts_date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"]),
                "rf_id": ["SPX", "SPX", "SPX"],
                "moneyness": [100.0, 80.0, 100.0],  # 80 missing for 01-03
                "maturity_days": [30, 30, 30],
                "tenor": ["1M", "1M", "1M"],
                "implied_vol": [0.20, 0.25, 0.21],
            }
        )

        ref_data = pd.DataFrame(
            {
                "scenario_num": [1],
                "from_date": pd.to_datetime(["2024-01-02"]),
                "to_date": pd.to_datetime(["2024-01-03"]),
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        # Only moneyness 100 should be in results (moneyness 80 missing to_date)
        assert len(result) == 1
        assert result["moneyness"].iloc[0] == 100.0

    def test_zero_vol_relative_shock(self):
        """Test relative shock with zero from_vol returns 0.0."""
        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05", "2024-01-05"]),
                "ts_date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "rf_id": ["SPX", "SPX"],
                "moneyness": [100.0, 100.0],
                "maturity_days": [30, 30],
                "tenor": ["1M", "1M"],
                "implied_vol": [0.0, 0.21],  # Zero vol at from_date
            }
        )

        ref_data = pd.DataFrame(
            {
                "scenario_num": [1],
                "from_date": pd.to_datetime(["2024-01-02"]),
                "to_date": pd.to_datetime(["2024-01-03"]),
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=ShockType.RELATIVE,
        )

        assert len(result) == 1
        assert result["shock"].iloc[0] == 0.0

    def test_empty_vol_data(self, sample_ref_data):
        """Test with empty vol data returns empty result."""
        empty_vol = pd.DataFrame(
            columns=["as_of_date", "ts_date", "rf_id", "moneyness", "maturity_days", "tenor", "implied_vol"]
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=sample_ref_data,
            in_file=empty_vol,
            shock_type=ShockType.ABSOLUTE,
        )

        assert len(result) == 0

    def test_empty_ref_data(self, sample_vol_data):
        """Test with empty ref data returns empty result."""
        empty_ref = pd.DataFrame(columns=["scenario_num", "from_date", "to_date"])

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=empty_ref,
            in_file=sample_vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        assert len(result) == 0

    def test_multiple_tenors_with_maturity_days(self):
        """Test shock generation with multiple tenors aligned to maturity_days."""
        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05"] * 4),
                "ts_date": pd.to_datetime(
                    ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]
                ),
                "rf_id": ["SPX", "SPX", "SPX", "SPX"],
                "moneyness": [100.0, 100.0, 100.0, 100.0],
                "maturity_days": [30, 90, 30, 90],  # 1M=30, 3M=90
                "tenor": ["1M", "3M", "1M", "3M"],
                "implied_vol": [0.20, 0.18, 0.22, 0.19],
            }
        )

        ref_data = pd.DataFrame(
            {
                "scenario_num": [1],
                "from_date": pd.to_datetime(["2024-01-02"]),
                "to_date": pd.to_datetime(["2024-01-03"]),
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        assert len(result) == 2
        tenors = set(result["tenor"].tolist())
        assert tenors == {"1M", "3M"}

    def test_different_maturity_days_same_tenor(self):
        """Test that different maturity_days with same tenor bucket are handled separately."""
        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05"] * 4),
                "ts_date": pd.to_datetime(
                    ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]
                ),
                "rf_id": ["SPX", "SPX", "SPX", "SPX"],
                "moneyness": [100.0, 100.0, 100.0, 100.0],
                "maturity_days": [29, 30, 29, 30],  # Different days, same 1M bucket
                "tenor": ["1M", "1M", "1M", "1M"],
                "implied_vol": [0.20, 0.22, 0.21, 0.24],
            }
        )

        ref_data = pd.DataFrame(
            {
                "scenario_num": [1],
                "from_date": pd.to_datetime(["2024-01-02"]),
                "to_date": pd.to_datetime(["2024-01-03"]),
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        # Should have 2 results - one for each maturity_days
        assert len(result) == 2
        # Both have 1M tenor
        assert all(result["tenor"] == "1M")


# =============================================================================
# File I/O Integration Tests
# =============================================================================


class TestFileIO:
    """Tests for file-based operations."""

    def test_gen_iv_shocks_from_files(self, temp_dir):
        """Test full file-based workflow."""
        # Create ref data file
        ref_file = temp_dir / "ref_data.csv"
        ref_file.write_text(
            "scenario_num,from_date,to_date\n" "1,2024-01-02,2024-01-03\n"
        )

        # Create vol data file with maturity_days
        vol_file = temp_dir / "vol_data.csv"
        vol_file.write_text(
            "as_of_date,ts_date,rf_id,moneyness,maturity_days,tenor,implied_vol\n"
            "2024-01-05,2024-01-02,SPX,100,30,1M,0.20\n"
            "2024-01-05,2024-01-03,SPX,100,30,1M,0.22\n"
        )

        out_file = temp_dir / "shocks.csv"

        gen_iv_shocks_from_files(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data_path=ref_file,
            in_file_path=vol_file,
            out_file_path=out_file,
            shock_type=ShockType.ABSOLUTE,
        )

        assert out_file.exists()

        result = pd.read_csv(out_file)
        assert len(result) == 1
        assert result["shock"].iloc[0] == pytest.approx(0.02)

    def test_output_file_format(self, temp_dir):
        """Test output file has correct columns and format."""
        ref_file = temp_dir / "ref_data.csv"
        ref_file.write_text(
            "scenario_num,from_date,to_date\n" "1,2024-01-02,2024-01-03\n"
        )

        vol_file = temp_dir / "vol_data.csv"
        vol_file.write_text(
            "as_of_date,ts_date,rf_id,moneyness,maturity_days,tenor,implied_vol\n"
            "2024-01-05,2024-01-02,SPX,100,30,1M,0.20\n"
            "2024-01-05,2024-01-03,SPX,100,30,1M,0.22\n"
        )

        out_file = temp_dir / "shocks.csv"

        gen_iv_shocks_from_files(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data_path=ref_file,
            in_file_path=vol_file,
            out_file_path=out_file,
            shock_type=ShockType.ABSOLUTE,
        )

        result = pd.read_csv(out_file)
        expected_columns = ["scenario_num", "rf_id", "moneyness", "tenor", "shock"]
        assert list(result.columns) == expected_columns


# =============================================================================
# CLI Tests
# =============================================================================


class TestCLI:
    """Tests for command line interface."""

    def test_parse_args_all_required(self):
        """Test parsing all required arguments."""
        args = parse_args(
            [
                "--as-of-date",
                "2024-01-05",
                "--rf-ids",
                "SPX,NDX",
                "--ref-data",
                "ref.csv",
                "--in-file",
                "vol.csv",
                "--out-file",
                "out.csv",
            ]
        )

        assert args.as_of_date == date(2024, 1, 5)
        assert args.rf_ids == "SPX,NDX"
        assert args.ref_data == Path("ref.csv")
        assert args.in_file == Path("vol.csv")
        assert args.out_file == Path("out.csv")
        assert args.shock_type == "absolute"  # default

    def test_parse_args_shock_type_relative(self):
        """Test parsing with relative shock type."""
        args = parse_args(
            [
                "--as-of-date",
                "2024-01-05",
                "--rf-ids",
                "SPX",
                "--ref-data",
                "ref.csv",
                "--in-file",
                "vol.csv",
                "--out-file",
                "out.csv",
                "--shock-type",
                "relative",
            ]
        )

        assert args.shock_type == "relative"

    def test_parse_args_missing_required(self):
        """Test missing required argument raises error."""
        with pytest.raises(SystemExit):
            parse_args(["--as-of-date", "2024-01-05"])

    def test_parse_args_invalid_shock_type(self):
        """Test invalid shock type raises error."""
        with pytest.raises(SystemExit):
            parse_args(
                [
                    "--as-of-date",
                    "2024-01-05",
                    "--rf-ids",
                    "SPX",
                    "--ref-data",
                    "ref.csv",
                    "--in-file",
                    "vol.csv",
                    "--out-file",
                    "out.csv",
                    "--shock-type",
                    "invalid",
                ]
            )

    def test_main_success(self, temp_dir):
        """Test main function runs successfully."""
        # Create ref data file
        ref_file = temp_dir / "ref_data.csv"
        ref_file.write_text(
            "scenario_num,from_date,to_date\n" "1,2024-01-02,2024-01-03\n"
        )

        # Create vol data file with maturity_days
        vol_file = temp_dir / "vol_data.csv"
        vol_file.write_text(
            "as_of_date,ts_date,rf_id,moneyness,maturity_days,tenor,implied_vol\n"
            "2024-01-05,2024-01-02,SPX,100,30,1M,0.20\n"
            "2024-01-05,2024-01-03,SPX,100,30,1M,0.22\n"
        )

        out_file = temp_dir / "shocks.csv"

        exit_code = main(
            [
                "--as-of-date",
                "2024-01-05",
                "--rf-ids",
                "SPX",
                "--ref-data",
                str(ref_file),
                "--in-file",
                str(vol_file),
                "--out-file",
                str(out_file),
            ]
        )

        assert exit_code == 0
        assert out_file.exists()

    def test_main_file_not_found(self, temp_dir):
        """Test main function handles file not found."""
        out_file = temp_dir / "shocks.csv"

        exit_code = main(
            [
                "--as-of-date",
                "2024-01-05",
                "--rf-ids",
                "SPX",
                "--ref-data",
                str(temp_dir / "nonexistent.csv"),
                "--in-file",
                str(temp_dir / "also_nonexistent.csv"),
                "--out-file",
                str(out_file),
            ]
        )

        assert exit_code == 1


# =============================================================================
# Performance/Stress Tests
# =============================================================================


class TestPerformance:
    """Performance-related tests."""

    def test_large_number_of_scenarios(self):
        """Test handling of many scenarios."""
        num_scenarios = 100
        ref_data = pd.DataFrame(
            {
                "scenario_num": list(range(1, num_scenarios + 1)),
                "from_date": pd.to_datetime(["2024-01-02"] * num_scenarios),
                "to_date": pd.to_datetime(["2024-01-03"] * num_scenarios),
            }
        )

        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05", "2024-01-05"]),
                "ts_date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "rf_id": ["SPX", "SPX"],
                "moneyness": [100.0, 100.0],
                "maturity_days": [30, 30],
                "tenor": ["1M", "1M"],
                "implied_vol": [0.20, 0.22],
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        assert len(result) == num_scenarios

    def test_large_grid(self):
        """Test handling of large vol surface grid."""
        moneyness_values = [70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130]
        # Map tenors to maturity_days
        tenor_to_days = {
            "1W": 7, "2W": 14, "1M": 30, "2M": 60, "3M": 90,
            "6M": 180, "9M": 270, "1Y": 365, "2Y": 730
        }
        rf_ids = ["SPX", "NDX", "RUT"]

        records = []
        for ts_date in ["2024-01-02", "2024-01-03"]:
            for rf_id in rf_ids:
                for moneyness_val in moneyness_values:
                    for tenor, maturity_days in tenor_to_days.items():
                        records.append(
                            {
                                "as_of_date": "2024-01-05",
                                "ts_date": ts_date,
                                "rf_id": rf_id,
                                "moneyness": float(moneyness_val),
                                "maturity_days": maturity_days,
                                "tenor": tenor,
                                "implied_vol": 0.20 + (moneyness_val - 100) * 0.001,
                            }
                        )

        vol_data = pd.DataFrame(records)
        vol_data["as_of_date"] = pd.to_datetime(vol_data["as_of_date"])
        vol_data["ts_date"] = pd.to_datetime(vol_data["ts_date"])

        ref_data = pd.DataFrame(
            {
                "scenario_num": [1],
                "from_date": pd.to_datetime(["2024-01-02"]),
                "to_date": pd.to_datetime(["2024-01-03"]),
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=rf_ids,
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        expected_count = len(moneyness_values) * len(tenor_to_days) * len(rf_ids)
        assert len(result) == expected_count

    def test_full_scale_performance(self):
        """Test full-scale performance: 500 rf_ids × 30 moneyness × 20 tenors.

        This is a performance benchmark to verify the optimized implementation
        can handle production-scale data within reasonable time and memory.
        """
        import time

        # Full scale: 500 rf_ids × 30 moneyness × 20 tenors = 300,000 grid points
        num_rf_ids = 500
        rf_ids = [f"RF_{i:03d}" for i in range(num_rf_ids)]
        moneyness_values = [70 + i * 2 for i in range(30)]  # 30 values: 70, 72, ..., 128
        tenor_to_days = {
            "1W": 7, "2W": 14, "3W": 21, "1M": 30, "6W": 42,
            "2M": 60, "3M": 90, "4M": 120, "5M": 150, "6M": 180,
            "7M": 210, "8M": 240, "9M": 270, "10M": 300, "11M": 330,
            "1Y": 365, "15M": 450, "18M": 540, "2Y": 730, "3Y": 1095,
        }  # 20 tenors

        # Create vol surface data for 2 dates
        records = []
        for ts_date in ["2024-01-02", "2024-01-03"]:
            for rf_id in rf_ids:
                for m_val in moneyness_values:
                    for tenor, mat_days in tenor_to_days.items():
                        records.append({
                            "as_of_date": "2024-01-05",
                            "ts_date": ts_date,
                            "rf_id": rf_id,
                            "moneyness": float(m_val),
                            "maturity_days": mat_days,
                            "tenor": tenor,
                            "implied_vol": 0.20 + (m_val - 100) * 0.001,
                        })

        vol_data = pd.DataFrame(records)
        vol_data["as_of_date"] = pd.to_datetime(vol_data["as_of_date"])
        vol_data["ts_date"] = pd.to_datetime(vol_data["ts_date"])

        # 10 scenarios
        num_scenarios = 10
        ref_data = pd.DataFrame({
            "scenario_num": list(range(1, num_scenarios + 1)),
            "from_date": pd.to_datetime(["2024-01-02"] * num_scenarios),
            "to_date": pd.to_datetime(["2024-01-03"] * num_scenarios),
        })

        # Verify data scale
        grid_points = num_rf_ids * len(moneyness_values) * len(tenor_to_days)
        assert grid_points == 300_000, f"Expected 300,000 grid points, got {grid_points}"
        assert len(vol_data) == grid_points * 2  # 2 dates

        # Run and time the shock generation
        start_time = time.time()
        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=rf_ids,
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=ShockType.ABSOLUTE,
        )
        elapsed_time = time.time() - start_time

        # Verify correctness
        expected_results = grid_points * num_scenarios  # 3,000,000 results
        assert len(result) == expected_results, f"Expected {expected_results} results, got {len(result)}"

        # Verify all scenarios are present
        assert set(result["scenario_num"].unique()) == set(range(1, num_scenarios + 1))

        # Verify shock values are zero (same vol on both dates)
        assert (result["shock"] == 0.0).all()

        # Performance assertion: should complete in under 30 seconds
        # (actual time should be much faster, but allowing buffer for CI variability)
        assert elapsed_time < 30.0, f"Performance too slow: {elapsed_time:.2f}s"

        # Log performance for visibility
        print(f"\nFull-scale performance: {elapsed_time:.2f}s for {expected_results:,} results")
        print(f"  Grid points: {grid_points:,}")
        print(f"  Scenarios: {num_scenarios}")
        print(f"  Throughput: {expected_results / elapsed_time:,.0f} results/second")


# =============================================================================
# Data Validation Tests
# =============================================================================


class TestDataValidation:
    """Tests for data validation and edge cases in data."""

    def test_negative_implied_vol(self):
        """Test handling of negative implied vol values."""
        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05", "2024-01-05"]),
                "ts_date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "rf_id": ["SPX", "SPX"],
                "moneyness": [100.0, 100.0],
                "maturity_days": [30, 30],
                "tenor": ["1M", "1M"],
                "implied_vol": [-0.05, 0.20],  # Negative vol (unusual but possible)
            }
        )

        ref_data = pd.DataFrame(
            {
                "scenario_num": [1],
                "from_date": pd.to_datetime(["2024-01-02"]),
                "to_date": pd.to_datetime(["2024-01-03"]),
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        # Should still calculate: 0.20 - (-0.05) = 0.25
        assert len(result) == 1
        assert result["shock"].iloc[0] == pytest.approx(0.25)

    def test_very_small_vol_values(self):
        """Test handling of very small vol values."""
        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05", "2024-01-05"]),
                "ts_date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "rf_id": ["SPX", "SPX"],
                "moneyness": [100.0, 100.0],
                "maturity_days": [30, 30],
                "tenor": ["1M", "1M"],
                "implied_vol": [0.0001, 0.0002],
            }
        )

        ref_data = pd.DataFrame(
            {
                "scenario_num": [1],
                "from_date": pd.to_datetime(["2024-01-02"]),
                "to_date": pd.to_datetime(["2024-01-03"]),
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=ShockType.RELATIVE,
        )

        # (0.0002 - 0.0001) / 0.0001 = 1.0 (100% increase)
        assert result["shock"].iloc[0] == pytest.approx(1.0)

    def test_duplicate_vol_entries(self):
        """Test handling of duplicate vol entries (uses first)."""
        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05"] * 3),
                "ts_date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"]),
                "rf_id": ["SPX", "SPX", "SPX"],
                "moneyness": [100.0, 100.0, 100.0],
                "maturity_days": [30, 30, 30],
                "tenor": ["1M", "1M", "1M"],
                "implied_vol": [0.20, 0.25, 0.22],  # Duplicate for 01-02
            }
        )

        ref_data = pd.DataFrame(
            {
                "scenario_num": [1],
                "from_date": pd.to_datetime(["2024-01-02"]),
                "to_date": pd.to_datetime(["2024-01-03"]),
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        # Should use first match (0.20)
        assert len(result) == 1
        assert result["shock"].iloc[0] == pytest.approx(0.02)  # 0.22 - 0.20


# =============================================================================
# Maturity Days Specific Tests
# =============================================================================


class TestMaturityDays:
    """Tests specific to maturity_days functionality."""

    def test_maturity_days_used_for_lookup(self):
        """Test that maturity_days is used for vol lookup, not tenor."""
        # Same tenor but different maturity_days should return different vols
        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05"] * 4),
                "ts_date": pd.to_datetime(
                    ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]
                ),
                "rf_id": ["SPX", "SPX", "SPX", "SPX"],
                "moneyness": [100.0, 100.0, 100.0, 100.0],
                "maturity_days": [28, 32, 28, 32],  # Both within 1M bucket
                "tenor": ["1M", "1M", "1M", "1M"],
                "implied_vol": [0.18, 0.22, 0.19, 0.24],
            }
        )

        ref_data = pd.DataFrame(
            {
                "scenario_num": [1],
                "from_date": pd.to_datetime(["2024-01-02"]),
                "to_date": pd.to_datetime(["2024-01-03"]),
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        # Should have 2 results for the 2 different maturity_days
        assert len(result) == 2

        # Verify shocks are calculated correctly for each maturity_days
        # 28 days: 0.19 - 0.18 = 0.01
        # 32 days: 0.24 - 0.22 = 0.02
        shocks = sorted(result["shock"].tolist())
        assert shocks[0] == pytest.approx(0.01)
        assert shocks[1] == pytest.approx(0.02)

    def test_mismatched_maturity_days_skipped(self):
        """Test that grid points with mismatched maturity_days are skipped."""
        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05"] * 2),
                "ts_date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "rf_id": ["SPX", "SPX"],
                "moneyness": [100.0, 100.0],
                "maturity_days": [30, 31],  # Different maturity_days across dates
                "tenor": ["1M", "1M"],
                "implied_vol": [0.20, 0.22],
            }
        )

        ref_data = pd.DataFrame(
            {
                "scenario_num": [1],
                "from_date": pd.to_datetime(["2024-01-02"]),
                "to_date": pd.to_datetime(["2024-01-03"]),
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        # No matching pairs - should be empty
        assert len(result) == 0

    def test_tenor_preserved_in_output(self):
        """Test that tenor is preserved in output while maturity_days used for lookup."""
        vol_data = pd.DataFrame(
            {
                "as_of_date": pd.to_datetime(["2024-01-05"] * 4),
                "ts_date": pd.to_datetime(
                    ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]
                ),
                "rf_id": ["SPX", "SPX", "SPX", "SPX"],
                "moneyness": [100.0, 100.0, 100.0, 100.0],
                "maturity_days": [30, 90, 30, 90],
                "tenor": ["1M", "3M", "1M", "3M"],
                "implied_vol": [0.20, 0.18, 0.22, 0.19],
            }
        )

        ref_data = pd.DataFrame(
            {
                "scenario_num": [1],
                "from_date": pd.to_datetime(["2024-01-02"]),
                "to_date": pd.to_datetime(["2024-01-03"]),
            }
        )

        result = gen_iv_shocks(
            as_of_date=date(2024, 1, 5),
            rf_id_list=["SPX"],
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=ShockType.ABSOLUTE,
        )

        # Check tenors are preserved in output
        tenors = set(result["tenor"].tolist())
        assert tenors == {"1M", "3M"}

        # maturity_days should NOT be in output
        assert "maturity_days" not in result.columns
