# Robot profiles

A robot profile is one YAML file with the values of one robot type that the training configs use, such as noise levels, delay ranges, the camera mount and the motor heat model.
A config selects a profile with the top-level key `robot_profile: <name>` and reads a value as `'@robot:<section>.<name>'`.
`g1_29dof.yaml` is a generic profile of the Unitree G1 with 29 joints and one depth camera on the head, and `data/g1_29dof/` holds its data files.

## A profile for another robot

1. Copy `g1_29dof.yaml` to `<your_name>.yaml` and set `name: <your_name>`.
2. Copy `data/g1_29dof/` to `data/<your_name>/` and point the `datasets` at your files.
3. Set the values that you measured on your robot. An offset of your robot unit goes in as the centre of its range.
4. Keep the keys: a config reads them by name, and a missing key is an error at load time.
5. Set `robot_profile: <your_name>` in the config.
