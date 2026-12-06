#!/bin/bash
set -e -x

# Install a system package required by our library
yum install -v -y atlas-devel lapack-devel gsl-devel netcdf

# Compile wheels
for PYBIN in /opt/python/cp39*/bin; do
    "${PYBIN}/pip" install -r /io/dev-requirements-3.9.txt
    "${PYBIN}/pip" wheel --no-deps --no-build-isolation /io/ -w wheelhouse/
done
for PYBIN in /opt/python/cp310*/bin; do
    "${PYBIN}/pip" install -r /io/dev-requirements-3.10.txt
    "${PYBIN}/pip" wheel --no-deps --no-build-isolation /io/ -w wheelhouse/
done
for PYBIN in /opt/python/cp311*/bin; do
    "${PYBIN}/pip" install -r /io/dev-requirements-3.11.txt
    "${PYBIN}/pip" wheel --no-deps --no-build-isolation /io/ -w wheelhouse/
done
for PYBIN in /opt/python/cp312*/bin; do
    "${PYBIN}/pip" install -r /io/dev-requirements-3.12.txt
    "${PYBIN}/pip" wheel --no-deps --no-build-isolation /io/ -w wheelhouse/
done
for PYBIN in /opt/python/cp313*/bin; do
    "${PYBIN}/pip" install -r /io/dev-requirements-3.13.txt
    "${PYBIN}/pip" wheel --no-deps --no-build-isolation /io/ -w wheelhouse/
done
for PYBIN in /opt/python/cp314*/bin; do
    "${PYBIN}/pip" install -r /io/dev-requirements-3.14.txt
    "${PYBIN}/pip" wheel --no-deps --no-build-isolation /io/ -w wheelhouse/
done
for PYBIN in /opt/python/cp315*/bin; do
    "${PYBIN}/pip" install -r /io/dev-requirements-3.15.txt
    "${PYBIN}/pip" wheel --no-deps --no-build-isolation /io/ -w wheelhouse/
done

# Bundle external shared libraries into the wheels
for whl in wheelhouse/*.whl; do
    auditwheel repair "$whl" -w /io/wheelhouse/
done


# Install packages and test
# Disable TkAgg backend, since manylinux container does not seem to have
# libtk8.5.so.
echo "backend : Agg" > matplotlibrc
export MATPLOTLIBRC=$PWD

for PYBIN in /opt/python/cp39*/bin; do
    # Install the dependencies needed for running the tests.
    "${PYBIN}/pip" install -r /io/test-requirements.txt "numpy<2" --prefer-binary
    # Install the PyGeode wheel that was created in an earlier stage above.
    "${PYBIN}/pip" install pygeode --no-index --no-deps -f /io/wheelhouse
    "${PYBIN}/pip" install pygeode
    # Run the unit tests and regression tests.
    (cd "/io/tests"; "${PYBIN}/nosetests")
    (cd "/io/tests/issues"; "${PYBIN}/nosetests")
done

for PYBIN in /opt/python/cp31[0-5]*/bin; do
    # Install the dependencies needed for running the tests.
    "${PYBIN}/pip" install --upgrade -r /io/test-requirements.txt --prefer-binary
    # Install the PyGeode wheel that was created in an earlier stage above.
    "${PYBIN}/pip" install pygeode --no-index --no-deps -f /io/wheelhouse
    "${PYBIN}/pip" install pygeode --only-deps
    # Run the unit tests and regression tests.
    (cd "/io/tests"; "${PYBIN}/nosetests")
    (cd "/io/tests/issues"; "${PYBIN}/nosetests")
done

