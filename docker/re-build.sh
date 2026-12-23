#!/bin/bash
./limpia.sh
sudo docker image rm docker-metadock:latest
sudo docker build -t docker-metadock .
