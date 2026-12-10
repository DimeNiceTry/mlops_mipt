FROM nvcr.io/nvidia/tritonserver:25.08-py3

RUN python3 -m pip install --no-cache-dir numpy==2.2.6 Pillow==11.3.0
COPY preprocessing.py /opt/hw03/preprocessing.py
ENV PYTHONPATH=/opt/hw03
