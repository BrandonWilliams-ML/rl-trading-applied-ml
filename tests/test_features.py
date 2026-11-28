import pandas as pd

from rl_trading.features import FEATURE_COLUMNS, make_features


def test_features_are_causal_and_have_expected_columns():
    df = pd.DataFrame({
        "Open": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
        "High": [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
        "Low": [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        "Close": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
        "Volume": [100] * 12,
    })
    result = make_features(df)
    assert list(result.columns) == FEATURE_COLUMNS
    assert result.iloc[-1].notna().all()
    changed_future = df.copy()
    changed_future.loc[11, "Close"] = 1000
    # Earlier rows must be unchanged when only a future close is changed.
    earlier = make_features(changed_future).iloc[:11]
    pd.testing.assert_frame_equal(result.iloc[:11], earlier)
