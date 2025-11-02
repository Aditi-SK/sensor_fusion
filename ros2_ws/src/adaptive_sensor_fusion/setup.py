from setuptools import setup, find_packages

#print("Detected packages:", find_packages())

setup(
    name='adaptive_sensor_fusion',
    version='1.0.0',
    packages=find_packages(),  # dynamically finds sub-packages
    install_requires=['setuptools'],
    zip_safe=True,
    author='Aditi',
    author_email='skaditi47@gmail.com',
    description='Adaptive Sensor Fusion Package',
    license='MIT',
    entry_points={
        'console_scripts': [
            'sensor_fusion_node=adaptive_sensor_fusion.ros2_nodes.sensor_fusion_node:main',
        ],
    },
)

