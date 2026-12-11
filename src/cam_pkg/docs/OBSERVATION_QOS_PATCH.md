# Required subscriber QoS patch

Both Python observation buffers must subscribe with sensor-data QoS because the
refactored camera publisher is best effort:

```python
node.create_subscription(
    SynchronizedImages,
    "/camera/synchronized_images",
    self._image_callback,
    rclpy.qos.qos_profile_sensor_data,
)
```

Apply this in:

- `act_pkg/act_pkg/observation_buffer.py`
- `touch_pkg/touch_pkg/observation_buffer.py`

A reliable subscriber is not compatible with a best-effort publisher.
