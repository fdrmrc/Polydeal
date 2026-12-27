FROM dealii/dealii:v9.8.0-noble@sha256:07ee81e527aaa1278289c7e8e05439a674a13c129fb3c5f72c357fe875fa06d3 AS ci

# Use the version targeted by .clang-format instead of the image's newer formatter.
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends clang-format-16 \
    && ln -sf /usr/bin/clang-format-16 /usr/local/bin/clang-format \
    && rm -rf /var/lib/apt/lists
USER dealii

FROM ci AS development

# Free UID/GID 1000 so Dev Containers can map dealii to the Linux host user.
USER root
RUN userdel ubuntu
USER dealii