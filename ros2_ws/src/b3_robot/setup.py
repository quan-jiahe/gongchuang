from setuptools import setup

setup(name='b3_robot',version='0.1.0',packages=['b3_robot'],package_data={'b3_robot':['review.html']},
      data_files=[('share/ament_index/resource_index/packages',['resource/b3_robot']),
                  ('share/b3_robot',['package.xml']),
                  ('share/b3_robot/launch',['launch/bringup.launch.py'])],
      entry_points={'console_scripts':['base = b3_robot.base:main',
                                       'wheel_test = b3_robot.wheel_test:main',
                                       'perception = b3_robot.perception:main']})
