"""Deep-learning models used by the multi-agent system.

    weekly_trajectory   W2 LSTM on weekly aggregates: next-week behaviour forecast.

Inputs are read from the W2/W4 workshops (exports, splits); outputs are written
to ``deep_models/artifacts/`` so the workshop folders are never modified.
"""
