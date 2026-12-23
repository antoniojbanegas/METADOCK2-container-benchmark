FROM nvidia/cuda:11.8.0-base-ubuntu22.04
COPY ./metadock_shuttle /opt
ENV PATH="/opt/Tools/bin:/opt/Tools/include:/usr/local/cuda/bin:$PATH"
ENV LD_LIBRARY_PATH="/opt/Tools/lib:./:/opt:/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
ENV BABEL_LIBDIR="/Tools/lib/openbabel:/opt/Tools/lib/openbabel/3.1.0:/opt/Tools/lib:./:/opt:/opt/Tools/share"
