#!/bin/bash
while kill -0 376400 2>/dev/null; do timeout 5 tail -f /dev/null; done
exec /media/psf/line-e-boundary-state-paper/research/2026-11-26_two_metric_slice_v2/route2_ernst_delay/kernel/batch2.sh
