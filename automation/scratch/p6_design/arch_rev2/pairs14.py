PAIRS = [
("""    dates: np.ndarray | None; returns: np.ndarray | None; rv: np.ndarray | None   # read-only slices
    rv_estimator: str | None; returns_measure: str | None""",
 """    dates: np.ndarray | None; returns: np.ndarray | None; rv: np.ndarray | None   # read-only slices; dates are
                                                #   session dates (VF12 session_dates), the last one is the origin
    rv_estimator: str | None; returns_measure: str | None; rv_measure: str | None   # non-"P" -> the forecaster raises (VF7)"""),
("""class Forecaster(Protocol):                     # the evaluator's protocol; roughvol forecasters implement it too
    forecaster_id: str""",
 """class Forecaster(Protocol):                     # the evaluator's protocol; roughvol forecasters implement it too
    forecaster_id: str                          # optional attributes read with getattr: window (int | "expanding"),
                                                #   refit_every (int; overrides the evaluator's, VF7)"""),
]
