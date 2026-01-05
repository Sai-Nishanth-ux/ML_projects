# Photonix Photo Manager

**Author:** Nishanth G

A photo management application based on web technologies. Run it on your server and it will let you find what you want from your photo collection using any device. Smart filtering is made possible automatically by object recognition, location awareness, color analysis and other ML algorithms.

## Features

- Object recognition
- Face recognition
- Location awareness
- Color analysis
- Web-based interface accessible from any device

## Installing & Running

The easiest way to run it is with [Docker Compose](https://docs.docker.com/compose/install/#install-compose).

### Setup

1. Make volume directories for data stored outside the container:

```bash
mkdir -p data/photos
```

2. Bring up Docker Compose:

```bash
docker-compose up
```

3. Access the application at [http://localhost:8888/](http://localhost:8888/)

4. Create a user account and library:

```bash
docker-compose run photonix python photonix/manage.py createsuperuser --username USERNAME --email example@example.com
docker-compose run photonix python photonix/manage.py create_library USERNAME "My Library"
```

5. Add photos to `data/photos` folder - they will be detected and imported automatically.

## Development

Use the `Makefile` and `docker-compose.dev.yml` for development:

```bash
mkdir -p data/photos
make build
make start
```

Access shell for development:

```bash
make shell
```

## Testing

```bash
make test
```

## License

See LICENSE file for details.
