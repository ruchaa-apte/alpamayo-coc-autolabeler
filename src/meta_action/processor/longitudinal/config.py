# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from meta_action.processor.common import OFFROAD, Threshold

# Off-road speed signal is noisy, so derived accel jitters; raise the low/high
# accel cutoffs (see scripts/_offroad_threshold_probe). Speed band unchanged.
_ACC_LOW = 0.5 if OFFROAD else 0.1
_ACC_HIGH = 2.5 if OFFROAD else 1.25  # dataset-wide ~p97 (55 runs)

LONGITUDINAL_SEGMENTATION_THRESHOLDS = [
    Threshold("agent_speed_along_heading", 0.3),
    Threshold("agent_speed_along_heading", -0.3),
    Threshold("agent_acceleration", _ACC_LOW),  # low acceleration
    Threshold("agent_acceleration", -_ACC_LOW),  # low  deceleration
    Threshold("agent_acceleration", _ACC_HIGH),  # high acceleration
    Threshold("agent_acceleration", -_ACC_HIGH),  # high deceleration
]


# Caption-specific minimum segment lengths (in ticks) used for cleaning/merging.
# Values can be tuned; unspecified captions default to LONGITUDINAL_MIN_LEN_TICKS.
DEFAULT_LONGITUDINAL_MIN_LEN_TICKS = 8
DEFAULT_MIN_LEN_TICKS_MAINTAIN_SPEED = 12
LONGITUDINAL_MIN_LEN_TICKS_BY_CAPTION = {
    # Longitudinal
    "GentleAcceleration": DEFAULT_LONGITUDINAL_MIN_LEN_TICKS,
    "StrongAcceleration": DEFAULT_LONGITUDINAL_MIN_LEN_TICKS,
    "GentleDeceleration": DEFAULT_LONGITUDINAL_MIN_LEN_TICKS,
    "StrongDeceleration": DEFAULT_LONGITUDINAL_MIN_LEN_TICKS,
    # MaintainSpeed typically needs longer to be meaningful; keep stricter default
    "MaintainSpeed": DEFAULT_MIN_LEN_TICKS_MAINTAIN_SPEED,
    "Stop": DEFAULT_LONGITUDINAL_MIN_LEN_TICKS,
    "Reverse": DEFAULT_LONGITUDINAL_MIN_LEN_TICKS,
}
