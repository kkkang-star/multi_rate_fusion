from setuptools import find_packages, setup

package_name = 'multi_rate_fusion'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='racecar',
    maintainer_email='bigkuna465@gmail.com',
    description='TODO: Package description',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'ground_truth_and_sensors_node = multi_rate_fusion.ground_truth_and_sensors_node:main',
            'fusion_estimator_node = multi_rate_fusion.fusion_estimator_node:main',
            'fusion_estimator_node2 = multi_rate_fusion.fusion_estimator_node2:main',
            'fusion_estimator_node3 = multi_rate_fusion.fusion_estimator_node3:main',
    ],
    },
)
