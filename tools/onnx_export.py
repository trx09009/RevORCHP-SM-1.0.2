"""Export the fitted one-stage ORC regressor as a double-precision ONNX graph."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def export_orc_onnx(model, path: Path) -> None:
    """Write the fitted 1.0.2 numeric boosting trees and target scaler to path.

    The direct_power model is a TransformedTargetRegressor containing one
    squared-error HistGradientBoostingRegressor for each output. Leaf values in
    sklearn's fitted predictors already include the learning rate.
    """
    regressors = model.regressor_.estimators_
    target_count = len(regressors)
    tree_count = len(regressors[0]._predictors)
    feature_count = model.regressor_.n_features_in_
    offsets = []
    trees = []
    next_root = 0
    max_depth = 0
    for reg in regressors:
        if (reg.loss != "squared_error" or len(reg._predictors) != tree_count
                or reg.n_trees_per_iteration_ != 1 or reg._preprocessor is not None):
            raise ValueError("Unsupported ORC regressor structure")
        for (tree,) in reg._predictors:
            records = tree.nodes
            if records["is_categorical"].any():
                raise ValueError("The ORC ONNX exporter requires numeric tree splits")
            offsets.append(next_root)
            trees.append(records)
            max_depth = max(max_depth, int(records["depth"].max()))
            next_root += len(records)

    # Number every tree node in one shared table. Terminal nodes point to
    # themselves, so all paths can take the same number of traversal steps.
    records = np.concatenate(trees)
    roots = np.asarray(offsets, dtype=np.int64)
    offsets = np.repeat(roots, [len(tree) for tree in trees])
    node_ids = np.arange(len(records), dtype=np.int64)
    is_leaf = records["is_leaf"].astype(bool)
    baseline = np.asarray([reg._baseline_prediction.item() for reg in regressors])
    data = {
        "roots": roots,
        "features": records["feature_idx"].astype(np.int64),
        "thresholds": records["num_threshold"],
        "left_child": np.where(is_leaf, node_ids, offsets + records["left"]),
        "right_child": np.where(is_leaf, node_ids, offsets + records["right"]),
        "missing_left": records["missing_go_to_left"].astype(bool),
        "leaf_values": records["value"],
        "ensemble_width": np.asarray([target_count * tree_count], dtype=np.int64),
        "target_shape": np.asarray([0, target_count, tree_count], dtype=np.int64),
        "num_targets_one": np.asarray([target_count, 1], dtype=np.int64),
        "baseline": baseline.reshape(1, target_count, 1),
        "tree_axis": np.asarray(2, dtype=np.int64),
        "last_tree": np.asarray(-1, dtype=np.int64),
        "target_scale": model.transformer_.scale_,
        "target_mean": model.transformer_.mean_,
    }
    initializers = [numpy_helper.from_array(array, name) for name, array in data.items()]
    nodes = []

    def op(kind, inputs, output, **attributes):
        nodes.append(helper.make_node(kind, inputs, [output], **attributes))
        return output

    batch = op("Shape", ["X"], "batch_size", start=0, end=1)
    shape = op("Concat", [batch, "ensemble_width"], "forest_shape", axis=0)
    state = op("Expand", ["roots", shape], "tree_roots")
    for depth in range(max_depth):
        feature = op("Gather", ["features", state], f"feature_{depth}")
        value = op("GatherElements", ["X", feature], f"value_{depth}", axis=1)
        threshold = op("Gather", ["thresholds", state], f"threshold_{depth}")
        compare = op("LessOrEqual", [value, threshold], f"compare_{depth}")
        missing = op("IsNaN", [value], f"missing_{depth}")
        default = op("Gather", ["missing_left", state], f"default_{depth}")
        missing_goes_left = op("And", [missing, default], f"missing_left_{depth}")
        take_left = op("Or", [compare, missing_goes_left], f"decision_{depth}")
        left = op("Gather", ["left_child", state], f"left_{depth}")
        right = op("Gather", ["right_child", state], f"right_{depth}")
        state = op("Where", [take_left, left, right], f"state_{depth}")

    values = op("Gather", ["leaf_values", state], "forest_values")
    by_target = op("Reshape", [values, "target_shape"], "tree_predictions")
    base_shape = op("Concat", [batch, "num_targets_one"], "baseline_shape", axis=0)
    baselines = op("Expand", ["baseline", base_shape], "baselines")
    terms = op("Concat", [baselines, by_target], "boosting_terms", axis=2)
    # Match sklearn's left-to-right accumulation, starting from its intercept.
    running = op("CumSum", [terms, "tree_axis"], "partial_sums")
    scaled = op("Gather", [running, "last_tree"], "scaled_output", axis=2)
    shifted = op("Mul", [scaled, "target_scale"], "unscaled_output")
    op("Add", [shifted, "target_mean"], "Y")

    graph = helper.make_graph(
        nodes, "RevORCHP-SM one-stage ORC",
        [helper.make_tensor_value_info("X", TensorProto.DOUBLE, ["batch", feature_count])],
        [helper.make_tensor_value_info("Y", TensorProto.DOUBLE, ["batch", target_count])],
        initializer=initializers,
    )
    exported = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)],
                                 ir_version=8, producer_name="revorchp_sm")
    onnx.checker.check_model(exported)
    onnx.save_model(exported, path)
